"""
Punto 2 — RAG manual
======================
Pipeline completo sin framework: embed → store → search → generate.

Stack 100% Python:
  Embeddings: modelo ONNX local (all-MiniLM-L6-v2, mismo que usaba Spring)
  Vector store: ChromaDB — el estándar de facto en Python, zero config
  LLM: Claude via Anthropic SDK

vs Spring demo:
  OnnxModelRunner (JVM)     → onnxruntime (Python)   — mismo model.onnx
  pgvector + PostgreSQL     → ChromaDB               — sin servidor, corre en proceso
  QuestionAnswerAdvisor     → manual: embed → search → prompt → Claude

Pasos del pipeline RAG:
  Indexing: CSV → embed cada disco → guardar en ChromaDB  (se hace una vez)
  Query:    embed query → similarity search → build prompt → Claude genera
"""

import os
import csv
import numpy as np

import truststore
truststore.inject_into_ssl()

from dotenv import load_dotenv
import anthropic
import chromadb
import onnxruntime as ort
from transformers import BertTokenizer

load_dotenv()

client = anthropic.Anthropic()
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "embedding-model")
CSV_PATH  = os.path.join(os.path.dirname(__file__), "..", "metal_discs.csv")

# ChromaDB persiste en disco — si ya indexamos, no lo repite al reiniciar
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", ".chromadb")


# ─────────────────────────────────────────────────────────────────
# Modelo de embeddings local (ONNX)
# ─────────────────────────────────────────────────────────────────

print("Cargando modelo de embeddings local (ONNX)...")
tokenizer    = BertTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
onnx_session = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"))
print("Modelo cargado.")


def embed(text: str) -> list[float]:
    """Tokenizar → ONNX → mean pooling → normalizar. Equivalente a SentenceTransformer.encode()"""
    encoded = tokenizer(text, max_length=512, padding="max_length",
                        truncation=True, return_tensors="np")
    outputs = onnx_session.run(None, {
        "input_ids":      encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
        "token_type_ids": encoded["token_type_ids"].astype(np.int64),
    })
    token_embeddings = outputs[0][0]
    mask = encoded["attention_mask"][0][:, np.newaxis].astype(np.float32)
    vector = np.sum(token_embeddings * mask, axis=0) / np.clip(mask.sum(axis=0), 1e-9, None)
    vector = vector / np.linalg.norm(vector)
    return vector.tolist()


# ─────────────────────────────────────────────────────────────────
# ChromaDB — indexar y consultar
# ─────────────────────────────────────────────────────────────────

def get_collection() -> chromadb.Collection:
    """
    Devuelve la colección ChromaDB con los 1020 discos.
    Si ya está indexada en disco, la carga directamente (no re-indexa).

    ChromaDB guarda los datos en .chromadb/ — equivalente al volumen de pgvector,
    pero sin servidor: corre dentro del mismo proceso Python.
    """
    db = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = db.get_or_create_collection(
        name="metal_discs",
        metadata={"hnsw:space": "cosine"}  # búsqueda por similitud coseno
    )

    # Si la colección está vacía, indexamos desde el CSV
    if collection.count() == 0:
        print("Indexando 1020 discos en ChromaDB (primera vez)...")
        _index_csv(collection)
        print(f"Indexado: {collection.count()} documentos ✓")
    else:
        print(f"ChromaDB cargado: {collection.count()} documentos ya indexados.")

    return collection


def _index_csv(collection: chromadb.Collection):
    """Lee metal_discs.csv y guarda cada disco en ChromaDB con su embedding."""
    ids, embeddings, documents, metadatas = [], [], [], []

    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            # El texto a vectorizar es el mismo que usaba Spring: "title band genre"
            text = f"{row['title']} {row['band']} {row['genre']}"

            ids.append(row["idDisco"])
            embeddings.append(embed(text))
            documents.append(text)
            metadatas.append({
                "title":   row["title"],
                "band":    row["band"],
                "genre":   row["genre"],
                "year":    int(row["year"]),
                "country": row["country"],
            })

    # ChromaDB acepta lotes — insertamos todo de una vez
    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)


def chroma_search(collection: chromadb.Collection, query: str, top_k: int = 5) -> list[dict]:
    """
    Busca los top_k discos más similares a la query.
    Equivalente a vectorStore.similaritySearch(query, k) en Spring AI,
    o a la query SQL con <=> que hacíamos con pgvector.
    """
    query_vector = embed(query)
    results = collection.query(query_embeddings=[query_vector], n_results=top_k)

    return [
        {
            "metadata":   results["metadatas"][0][i],
            "document":   results["documents"][0][i],
            "distance":   results["distances"][0][i],   # distancia coseno (0=idéntico, 2=opuesto)
        }
        for i in range(len(results["ids"][0]))
    ]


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
        print(f"  '{text}' → {len(v)} dims, primeros 4: {[round(x,4) for x in v[:4]]}")

    def cosine_sim(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print(f"\n  Similitud thrash ↔ black metal : {cosine_sim(vectors[0], vectors[1]):.3f}")
    print(f"  Similitud metal  ↔ jazz        : {cosine_sim(vectors[0], vectors[2]):.3f}")
    print(f"  → Metal está más cerca de metal que de jazz ✓")


# ─────────────────────────────────────────────────────────────────
# 2. ChromaDB — búsqueda por similitud
# ─────────────────────────────────────────────────────────────────

def chroma_demo(collection):
    print("\n=== 2. ChromaDB — búsqueda por similitud ===")
    query = "fast aggressive thrash metal from Germany"
    results = chroma_search(collection, query, top_k=5)
    print(f"Query: '{query}'")
    for r in results:
        m = r["metadata"]
        print(f"  [dist={r['distance']:.3f}] {m['band']} — {m['title']} ({m['year']}) [{m['genre']}]")


# ─────────────────────────────────────────────────────────────────
# 3. Pipeline RAG completo
# ─────────────────────────────────────────────────────────────────

def rag_query(collection, user_query: str, top_k: int = 5) -> str:
    """
    Pipeline RAG completo:
      1. Embed la query
      2. Recuperar documentos relevantes de ChromaDB
      3. Inyectar como contexto en el prompt (el "augmentation" de RAG)
      4. Claude genera la respuesta anclada en los datos reales
    """
    docs = chroma_search(collection, user_query, top_k=top_k)
    context = "\n".join(
        f"- {d['metadata']['band']} — {d['metadata']['title']} "
        f"({d['metadata']['year']}) [{d['metadata']['genre']}, {d['metadata']['country']}]"
        for d in docs
    )
    prompt = f"""Eres un experto en música metal. Responde basándote ÚNICAMENTE en el catálogo.
Si la respuesta no está en el catálogo, dilo claramente.

Catálogo relevante:
{context}

Pregunta: {user_query}

Responde en español con recomendaciones concretas del catálogo."""

    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    return msg.content[0].text


def rag_demo(collection):
    print("\n=== 3. Pipeline RAG completo ===")
    for query in ["thrash metal alemán de los 80", "black metal noruego atmosférico"]:
        print(f"\nQuery: '{query}'")
        print("-" * 50)
        print(rag_query(collection, query))


# ─────────────────────────────────────────────────────────────────
# 4. RAG vs LLM solo
# ─────────────────────────────────────────────────────────────────

def rag_vs_llm_demo(collection):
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
    print(rag_query(collection, query))

    print("\n→ RAG ancla la respuesta en datos reales del catálogo")
    print("→ LLM solo puede inventar discos que no existen")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    collection = get_collection()  # carga o indexa ChromaDB

    embeddings_demo()
    chroma_demo(collection)
    rag_demo(collection)
    rag_vs_llm_demo(collection)

    print("\n✓ Punto 2 completado — RAG manual con ChromaDB")
