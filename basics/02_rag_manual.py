"""
Punto 2 — RAG manual
======================
Pipeline completo sin framework: embed → search → generate.

Spring demo → Python equivalente:
  OnnxModelRunner (JVM)           → onnxruntime (Python) — mismo fichero model.onnx
  VectorStore (pgvector)          → psycopg2 + pgvector directo
  QuestionAnswerAdvisor           → manual: embed → SQL → prompt → Claude

Reutilizamos exactamente:
  - El mismo model.onnx que usa Spring (copiado de embedding-model/)
  - La misma tabla vector_store con los 1020 discos ya indexados
  - El mismo algoritmo de mean pooling que hace Spring AI internamente

Pasos del pipeline RAG:
  1. Indexing (ya hecho por Spring): texto → embedding → pgvector
  2. Query: embed query → similarity search → build prompt → Claude
"""

import os
import numpy as np

import truststore
truststore.inject_into_ssl()

from dotenv import load_dotenv
import anthropic
import psycopg2
from pgvector.psycopg2 import register_vector
import onnxruntime as ort
from transformers import BertTokenizer

load_dotenv()

client = anthropic.Anthropic()
DB_URL = "postgresql://app:app@localhost:5432/appdb"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "embedding-model")


# ─────────────────────────────────────────────────────────────────
# Modelo de embeddings local (mismo que usa Spring)
# ─────────────────────────────────────────────────────────────────

print("Cargando modelo de embeddings local (ONNX)...")
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
onnx_session = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"))
print("Modelo cargado.")


def embed(text: str) -> list[float]:
    """
    Convierte texto en un vector de 384 dimensiones.
    Replica exactamente lo que hace Spring AI con OnnxModelRunner:
      1. Tokenizar con BertTokenizer
      2. Pasar por el modelo ONNX
      3. Mean pooling sobre los token embeddings (ignorando padding)
    """
    encoded = tokenizer(
        text,
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="np"
    )

    outputs = onnx_session.run(None, {
        "input_ids": encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
        "token_type_ids": encoded["token_type_ids"].astype(np.int64),
    })

    # last_hidden_state: [1, seq_len, 384]
    token_embeddings = outputs[0][0]             # [seq_len, 384]
    mask = encoded["attention_mask"][0]          # [seq_len]

    # Mean pooling — promedia solo los tokens reales (mask=1), ignora el padding
    mask_expanded = mask[:, np.newaxis].astype(np.float32)
    sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=0)
    sum_mask = np.clip(mask_expanded.sum(axis=0), a_min=1e-9, a_max=None)
    vector = sum_embeddings / sum_mask

    # Normalizar a longitud 1 (cosine similarity equivale a dot product con vectores normalizados)
    vector = vector / np.linalg.norm(vector)
    return vector.tolist()


# ─────────────────────────────────────────────────────────────────
# 1. Embeddings — demostración
# ─────────────────────────────────────────────────────────────────

def embeddings_demo():
    print("\n=== 1. Embeddings con modelo ONNX local ===")

    texts = [
        "thrash metal fast aggressive Germany",
        "black metal norway cold atmospheric",
        "jazz smooth saxophone piano",
    ]

    vectors = [embed(t) for t in texts]

    for text, v in zip(texts, vectors):
        print(f"  '{text[:40]}' → vector[{len(v)} dims], primeros 4: {[round(x, 4) for x in v[:4]]}")

    def cosine_sim(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print(f"\n  Similitud thrash ↔ black metal : {cosine_sim(vectors[0], vectors[1]):.3f}")
    print(f"  Similitud metal  ↔ jazz        : {cosine_sim(vectors[0], vectors[2]):.3f}")
    print(f"  → Metal está más cerca de metal que de jazz ✓")


# ─────────────────────────────────────────────────────────────────
# 2. pgvector — búsqueda por similitud
# ─────────────────────────────────────────────────────────────────

def pgvector_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Embed la query y busca los top_k documentos más similares.
    Equivalente a vectorStore.similaritySearch(query, k) en Spring AI.
    Los embeddings ya están en pgvector — los calculó Spring al arrancar.
    """
    query_vector = embed(query)

    conn = psycopg2.connect(DB_URL)
    register_vector(conn)
    try:
        with conn.cursor() as cur:
            # <=> es el operador de distancia coseno de pgvector
            cur.execute("""
                SELECT content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM vector_store
                ORDER BY embedding <=> %s::vector
                LIMIT %s
            """, (query_vector, query_vector, top_k))

            return [
                {"content": row[0], "metadata": row[1], "similarity": float(row[2])}
                for row in cur.fetchall()
            ]
    finally:
        conn.close()


def pgvector_demo():
    print("\n=== 2. pgvector — búsqueda por similitud ===")

    query = "fast aggressive thrash metal from Germany"
    results = pgvector_search(query, top_k=5)

    print(f"Query: '{query}'")
    for r in results:
        meta = r["metadata"]
        print(f"  [{r['similarity']:.3f}] {meta['band']} — {meta['title']} ({meta['year']}) [{meta['genre']}]")


# ─────────────────────────────────────────────────────────────────
# 3. Pipeline RAG completo
# ─────────────────────────────────────────────────────────────────

def rag_query(user_query: str, top_k: int = 5) -> str:
    """
    Pipeline RAG completo — equivalente a lo que hace QuestionAnswerAdvisor en Spring:
      1. Embed la query
      2. Recuperar documentos relevantes de pgvector
      3. Inyectar documentos como contexto en el prompt (el "augmentation" de RAG)
      4. Claude genera la respuesta anclada en el contexto
    """
    docs = pgvector_search(user_query, top_k=top_k)

    context = "\n".join(
        f"- {d['metadata']['band']} — {d['metadata']['title']} "
        f"({d['metadata']['year']}) [{d['metadata']['genre']}, {d['metadata']['country']}]"
        for d in docs
    )

    prompt = f"""Eres un experto en música metal. Responde basándote ÚNICAMENTE en los discos del catálogo.
Si la respuesta no está en el catálogo, dilo claramente.

Catálogo relevante:
{context}

Pregunta: {user_query}

Responde en español con recomendaciones concretas del catálogo."""

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


def rag_demo():
    print("\n=== 3. Pipeline RAG completo ===")

    for query in ["thrash metal alemán de los 80", "black metal noruego atmosférico"]:
        print(f"\nQuery: '{query}'")
        print("-" * 50)
        print(rag_query(query))


# ─────────────────────────────────────────────────────────────────
# 4. RAG vs LLM solo
# ─────────────────────────────────────────────────────────────────

def rag_vs_llm_demo():
    print("\n=== 4. RAG vs LLM solo ===")

    query = "doom metal finlandés de los 90"

    print("[ LLM solo — puede alucinar ]")
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": f"Recomiéndame discos de {query}. Responde en español."}]
    )
    print(msg.content[0].text)

    print(f"\n[ RAG — anclado en catálogo de 1020 discos ]")
    print(rag_query(query))

    print("\n→ RAG ancla la respuesta en datos reales del catálogo")
    print("→ LLM solo puede inventar discos que no existen")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    embeddings_demo()
    pgvector_demo()
    rag_demo()
    rag_vs_llm_demo()

    print("\n✓ Punto 2 completado — RAG manual")
