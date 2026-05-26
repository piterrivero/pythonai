# Claude Python AI Demo

Un proyecto de aprendizaje progresivo para dominar AI Application Development en Python — desde llamadas directas a la API de Anthropic hasta agentes multi-step con LangGraph.

Referencia constante: el proyecto `../claude-spring-demo` en Java/Spring — cada patrón aquí es el equivalente Python de lo que ya conoces.

---

## Key Concepts

### What is an LLM?

A **Large Language Model (LLM)** is a mathematical model trained to predict the next token in a sequence of text. It does not "think" — it repeats one operation:

```
given this text → what is the most probable next token?
```

This is repeated thousands of times to produce a full response. The "large" part means it has billions of parameters (numerical weights) learned from massive text datasets. Claude, GPT-4, and Llama are all LLMs.

### What is a Transformer?

**Transformer** is the internal architecture that almost every modern AI model is built on. It is not a model — it is the blueprint. The same architecture is used for two very different purposes:

| Use | Type | Output | Examples |
|---|---|---|---|
| Generate text | LLM (large transformer) | Tokens of text | Claude, GPT-4, Llama |
| Represent meaning | Embedding Model (small transformer) | A vector of numbers | `all-MiniLM`, `nomic-embed` |

Both are transformers. The difference is what they were fine-tuned for and which part of the output you use.

### What is RAG?

**RAG (Retrieval Augmented Generation)** solves the core limitation of LLMs: their knowledge is frozen at training time. They know nothing about your documents or recent events.

RAG grounds the LLM's answers in real, retrieved context:

**Phase 1 — Indexing** (done once):
```
Your document
  → split into chunks
  → each chunk sent to an Embedding Model → produces a vector
  → vector stored in a Vector Database (ChromaDB)
```

**Phase 2 — Query** (every user request):
```
User question
  → Embedding Model → vector
  → Similarity Search in ChromaDB → top-K most similar chunks
  → Augmented Prompt = "Context: [chunks]\n\nQuestion: [query]"
  → LLM (Claude) → generated answer
```

The LLM does not search anything. All the searching happens in ChromaDB. Claude only receives the retrieved context and generates a coherent response from it.

### Orchestration Frameworks

**OpenAI** and **Anthropic** are companies that build and train LLMs. They expose their models via REST APIs.

**LangChain** and **Spring AI** are orchestration frameworks — they are not models. They provide abstractions to connect LLMs, embedding models, vector stores, memory, and tools without writing all the plumbing by hand.

```
Your Application
      │
      └── LangChain  ← orchestration framework (Python)
              ├── can use → Anthropic (Claude)
              ├── can use → OpenAI (GPT-4)
              ├── can use → Google (Gemini)
              └── can use → any LLM
```

LangChain is the Python equivalent of Spring AI.

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│           PYTHON SCRIPTS (basics/)                    │
│                                                       │
│  Script (entry point)                                 │
│       │                                               │
│  Functions (business logic)                           │
│       │                      │                        │
│  EmbeddingModel (ONNX)   Anthropic SDK                │
│  runs in-process              │                       │
│  all-MiniLM-L6-v2             │                       │
└───────┼───────────────────────┼───────────────────────┘
        │                       │
        ▼                       ▼
┌───────────────┐     ┌─────────────────────┐
│ VECTOR STORE  │     │  LLM (Claude)        │
│ ChromaDB      │     │  Anthropic API       │
│ local / disk  │     │  api.anthropic.com   │
└───────────────┘     └─────────────────────┘
```

The embedding model runs **in-process** — no separate server needed. ChromaDB also runs in-process with persistence to disk. The only external dependency is the Anthropic API for Claude.

---

## Tech Stack

| Component | Technology | Role | Spring equivalente |
|---|---|---|---|
| **LLM** | Anthropic Claude `claude-haiku-4-5` / `claude-sonnet-4-6` | Generation — produces the final answer | Same |
| **SDK** | `anthropic` Python SDK | Direct API calls to Claude | Spring AI `ChatClient` |
| **Orchestration** | LangChain (punto 3+) | Chains, tools, retrievers, memory | Spring AI |
| **Embedding Model** | `all-MiniLM-L6-v2` (ONNX, in-process) | Converts text to vectors — runs locally | Same model, ONNX Runner |
| **Vector Store** | ChromaDB (local, persistent) | Stores vectors, runs similarity search | pgvector |
| **Structured output** | Pydantic `BaseModel` + `model_validate_json()` | Deserialize JSON responses | Spring AI `BeanOutputConverter` |
| **Prompt templates** | Jinja2 `.j2` templates | Variables en prompts | Spring AI `.st` files |
| **Observability** | Langfuse Python SDK (`@observe`) | Tracing + prompt management | Langfuse REST manual |

---

## Prompt Templates

Los prompts viven en `basics/` como strings Jinja2 — no embebidos en el código de negocio. Las variables usan la sintaxis `{{ variable }}` de Jinja2.

```python
from jinja2 import Template

template = Template("Recomiéndame {{ max_results }} discos de {{ genre }}.")
prompt = template.render(genre="thrash metal", max_results=3)
```

**Por qué templates externos en vez de strings inline:**
- Editables sin tocar la lógica de negocio
- Cambios trackeables en git independientemente del código
- Langfuse UI puede gestionarlos con versionado y rollback

**Langfuse usa `{{ variable }}` (dobles llaves) — igual que Jinja2.** No hay conversión necesaria, al contrario que en Spring donde había que convertir `{{` → `{`.

---

## Setup

### 1. Clonar y crear entorno virtual

```bash
cd pythonai/
python3 -m venv .venv
source .venv/bin/activate        # activar siempre antes de trabajar
pip install -r requirements.txt
```

> **¿Por qué `.venv`?** Sin él, `pip install` instala globalmente en la Mac y todos los proyectos comparten versiones. El `.venv` aísla las dependencias por proyecto — equivalente a tener `pom.xml` independientes en Maven.

### 2. Configurar variables de entorno

Copia `.env.example` a `.env` y rellena:

```bash
cp .env.example .env
```

```
ANTHROPIC_API_KEY=sk-ant-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000
```

Las keys de Langfuse identifican el proyecto — `pk-lf-xxx` y `sk-lf-xxx` son del proyecto específico en Langfuse, no globales.

### 3. Infraestructura Langfuse (opcional)

Langfuse corre en Docker junto al proyecto Spring. Si quieres tracing y prompt management:

```bash
cd ../claude-spring-demo
docker compose up -d   # PostgreSQL :5432 + Langfuse :3000
```

Si Langfuse no está disponible, los scripts hacen fallback automático a templates locales.

### 4. Fix SSL Zscaler (obligatorio en esta Mac)

En cualquier script que haga llamadas HTTPS añadir al inicio:

```python
import truststore
truststore.inject_into_ssl()
```

Usa el keychain de macOS que ya confía en el certificado de Zscaler. Sin esto, toda llamada a la API de Anthropic falla con `CERTIFICATE_VERIFY_FAILED`.

### 5. Ejecutar un script

```bash
source .venv/bin/activate
python basics/00_anthropic_sdk.py
```

---

## Módulo 0 — Anthropic SDK directo

> **Archivo:** `basics/00_anthropic_sdk.py`
> **Equivalente Spring:** `ChatController.java` — llamada directa sin framework de orquestación

### Llamada básica

```python
import anthropic
client = anthropic.Anthropic()   # lee ANTHROPIC_API_KEY del entorno

message = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=256,
    messages=[
        {"role": "user", "content": "¿Qué es el death metal?"}
    ]
)
print(message.content[0].text)
```

`message.content` es una lista de bloques. El primero es siempre `TextBlock` para respuestas de texto.

### System prompt

```python
message = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=256,
    system="Eres un experto en metal extremo. Respondes en español.",  # parámetro separado
    messages=[
        {"role": "user", "content": "Recomiéndame un disco de thrash metal."}
    ]
)
```

> En Anthropic SDK el system prompt va como **parámetro `system=`**, no dentro del array `messages[]`. En Spring AI era `.system("...")` en el builder.

### Parámetros importantes

| Parámetro | Qué controla | Valores típicos |
|---|---|---|
| `model` | Qué Claude usar | `claude-haiku-4-5-20251001` (rápido/barato), `claude-sonnet-4-6` (mejor calidad) |
| `max_tokens` | Límite de tokens en la **respuesta** — si se alcanza, corta en seco | 256 (demo), 1024-4096 (producción) |
| `temperature` | Aleatoriedad del output | 0 (determinista), 0.3-0.7 (balanceado), 1.0+ (creativo) |

> Si la respuesta se corta abruptamente, es `max_tokens` demasiado bajo. Verifica con `message.stop_reason` — si es `"max_tokens"` se cortó; si es `"end_turn"` terminó naturalmente.

### Token counting

```python
print(message.usage.input_tokens)   # tokens del prompt
print(message.usage.output_tokens)  # tokens de la respuesta
```

Un token ≈ 0.75 palabras en español. Úsalo para estimar costes antes de escalar.

### Streaming

```python
with client.messages.stream(
    model="claude-haiku-4-5-20251001",
    max_tokens=256,
    messages=[{"role": "user", "content": "Explica qué es el blast beat."}]
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

Imprescindible en chatbots y UIs — el usuario ve texto llegando en tiempo real en vez de esperar la respuesta completa.

### Async SDK

```python
import asyncio
from anthropic import AsyncAnthropic

async def main():
    client = AsyncAnthropic()
    message = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=128,
        messages=[{"role": "user", "content": "¿Qué es el doom metal?"}]
    )
    print(message.content[0].text)

asyncio.run(main())
```

Usar `AsyncAnthropic` cuando el caller ya es async (FastAPI, LangChain async chains).

### Manejo de errores

```python
import time

def call_with_retry(prompt: str, max_retries: int = 3) -> str:
    for attempt in range(max_retries):
        try:
            msg = client.messages.create(...)
            return msg.content[0].text
        except anthropic.RateLimitError:
            wait = 2 ** attempt   # backoff exponencial: 1s, 2s, 4s
            time.sleep(wait)
        except anthropic.AuthenticationError as e:
            raise  # no reintentar — la key es inválida
        except anthropic.APIError as e:
            print(f"APIError {e.status_code}")
            raise
    raise RuntimeError("Max retries alcanzado")
```

Jerarquía de excepciones: `anthropic.AuthenticationError` (401), `anthropic.RateLimitError` (429), `anthropic.APIError` (base para todo).

---

## Módulo 1 — Prompting avanzado

> **Archivo:** `basics/01_prompting.py`
> **Equivalente Spring:** los endpoints `/recommend/structured`, `/recommend/fewshot`, `/recommend/cot`

### Structured output con Pydantic

```python
from pydantic import BaseModel

class DiscRecommendation(BaseModel):
    title: str
    band: str
    year: int
    genre: str
    reason: str

class RecommendationList(BaseModel):
    recommendations: list[DiscRecommendation]
```

```python
message = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=512,
    system="Responde SIEMPRE en JSON válido, sin texto adicional.",
    messages=[{
        "role": "user",
        "content": (
            "Recomiéndame 2 discos de black metal. "
            'Responde con este JSON: {"recommendations": [{"title": "...", "band": "...", '
            '"year": 0, "genre": "...", "reason": "..."}]}'
        )
    }]
)

# Claude a veces envuelve el JSON en ```json ... ``` — hay que limpiar
raw = message.content[0].text
if raw.startswith("```"):
    raw = raw.split("```")[1]
    if raw.startswith("json"):
        raw = raw[4:]
    raw = raw.strip()

result = RecommendationList.model_validate_json(raw)
```

> **vs Spring AI:** `BeanOutputConverter` generaba el JSON Schema automáticamente desde la clase Java y hacía la limpieza del markdown. En Python hay que describir el formato en el prompt y limpiar manualmente. LangChain `with_structured_output()` (Punto 3) recupera esa comodidad.

**Tres alternativas más robustas para structured output en Python:**

1. **Pydantic genera el schema:** `DiscRecommendation.model_json_schema()` → meterlo en el prompt
2. **Tool use para structured output:** definir un tool cuyo único propósito es recibir la respuesta — Claude rellena tools con más precisión que JSON libre
3. **LangChain `with_structured_output()`** (Punto 3) — el equivalente más cercano a Spring AI

### Few-shot prompting

```python
message = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=128,
    system="Describes discos en una línea con el estilo de los ejemplos.",
    messages=[
        # Ejemplos input → output en el historial
        {"role": "user",      "content": "Describe: Mayhem — De Mysteriis Dom Sathanas"},
        {"role": "assistant", "content": "🔥 Black metal noruego puro — crudo, oscuro, histórico."},
        {"role": "user",      "content": "Describe: Death — Symbolic"},
        {"role": "assistant", "content": "⚡ Death metal técnico en su cima."},
        # Query real
        {"role": "user",      "content": "Describe: Opeth — Blackwater Park"}
    ]
)
```

Los ejemplos van en el array `messages[]` como turnos anteriores de conversación. Claude imita el estilo exacto.

> **Cuándo usar few-shot:** cuando el output style es difícil de describir con palabras pero fácil de mostrar con ejemplos. Estabiliza outputs inconsistentes.

### Chain of Thought

```python
message = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=512,
    messages=[{
        "role": "user",
        "content": (
            "Quiero empezar con death metal viniendo del rock clásico.\n"
            "PASO 1: ¿Qué características del rock clásico sirven de puente?\n"
            "PASO 2: ¿Qué subgénero de death metal es más accesible?\n"
            "PASO 3: ¿Cuál es tu recomendación final y por qué?\n"
        )
    }]
)
```

> **Cuándo usar CoT:** cuando la respuesta requiere análisis, no solo pattern matching. Trades response length for reasoning quality. Reduce alucinaciones en tareas complejas.

### Jinja2 templates

```python
from jinja2 import Template

template = Template("""Eres un experto en {{ genre }}.
Recomienda discos de {{ country }}, década {{ decade }}s.
Máximo {{ max_results }} recomendaciones. Responde en español.""")

prompt = template.render(genre="black metal", country="Noruega", decade=1990, max_results=3)
```

Equivalente a los archivos `.st` de Spring AI. En producción los templates vivirían en archivos `.j2`.

### Langfuse prompt management

```python
from langfuse import Langfuse
langfuse = Langfuse()  # lee LANGFUSE_PUBLIC_KEY, SECRET_KEY, HOST del entorno

prompt_obj = langfuse.get_prompt("music-recommend")
prompt_text = prompt_obj.compile(description="thrash metal alemán", context="...")
```

- Las keys de Langfuse son **por proyecto** — identifican el proyecto directamente, sin config adicional
- Solo sirve prompts con label `production` — promover en UI tras crear cada versión
- Langfuse usa `{{ variable }}` igual que Jinja2 — no hay conversión necesaria (diferencia con Spring donde había que convertir `{{` → `{`)

---

## Módulo 2 — RAG manual

> **Archivo:** `basics/02_rag_manual.py`
> **Equivalente Spring:** `MusicController` + `MusicService` + `VectorStore`

### Embeddings con ONNX local

El modelo `all-MiniLM-L6-v2` corre en proceso usando el mismo `model.onnx` del proyecto Spring — los vectores son idénticos.

```python
import onnxruntime as ort
from transformers import BertTokenizer
import numpy as np

tokenizer    = BertTokenizer.from_pretrained("embedding-model/", local_files_only=True)
onnx_session = ort.InferenceSession("embedding-model/model.onnx")

def embed(text: str) -> list[float]:
    encoded = tokenizer(text, max_length=512, padding="max_length",
                        truncation=True, return_tensors="np")
    outputs = onnx_session.run(None, {
        "input_ids":      encoded["input_ids"].astype(np.int64),
        "attention_mask": encoded["attention_mask"].astype(np.int64),
        "token_type_ids": encoded["token_type_ids"].astype(np.int64),
    })
    # Mean pooling + normalización
    token_embeddings = outputs[0][0]
    mask = encoded["attention_mask"][0][:, np.newaxis].astype(np.float32)
    vector = np.sum(token_embeddings * mask, axis=0) / np.clip(mask.sum(axis=0), 1e-9, None)
    return (vector / np.linalg.norm(vector)).tolist()
```

> En producción sin Zscaler usar `sentence-transformers` — hace exactamente lo mismo en una línea: `SentenceTransformer("all-MiniLM-L6-v2").encode(text)`

### ChromaDB

```python
import chromadb

db = chromadb.PersistentClient(path=".chromadb")    # persiste en disco
collection = db.get_or_create_collection(
    name="metal_discs",
    metadata={"hnsw:space": "cosine"}              # similitud coseno
)

# Indexar documentos
collection.add(
    ids=["1", "2"],
    embeddings=[embed("Black Sabbath Heavy Metal"), embed("Kreator Thrash Metal")],
    documents=["Black Sabbath Heavy Metal", "Kreator Thrash Metal"],
    metadatas=[{"band": "Black Sabbath", "year": 1970}, {"band": "Kreator", "year": 1989}]
)

# Buscar
results = collection.query(
    query_embeddings=[embed("fast aggressive thrash germany")],
    n_results=5
)
```

**ChromaDB vs pgvector:**

| | ChromaDB | pgvector |
|---|---|---|
| **Setup** | Zero config, corre en proceso | Requiere PostgreSQL |
| **Ideal para** | Desarrollo, prototipos, scripts Python | Ya tienes PostgreSQL en producción |
| **Persistencia** | Fichero local (`.chromadb/`) | Base de datos PostgreSQL |
| **Stack** | 100% Python | PostgreSQL + extensión vector |

### Pipeline RAG completo

```python
def rag_query(user_query: str, top_k: int = 5) -> str:
    # 1. Embed la query
    query_vector = embed(user_query)

    # 2. Recuperar documentos relevantes (el "Retrieval" de RAG)
    results = collection.query(query_embeddings=[query_vector], n_results=top_k)
    context = "\n".join(
        f"- {m['band']} — {m['title']} ({m['year']}) [{m['genre']}]"
        for m in results["metadatas"][0]
    )

    # 3. Construir prompt con contexto (el "Augmented" de RAG)
    prompt = f"""Eres un experto en metal. Responde SOLO con discos del catálogo.
Catálogo relevante:
{context}
Pregunta: {user_query}"""

    # 4. Claude genera la respuesta anclada en datos reales (la "Generation" de RAG)
    msg = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    return msg.content[0].text
```

### RAG vs LLM solo

| | LLM solo | RAG |
|---|---|---|
| **Fuente de datos** | Conocimiento de entrenamiento | Documentos reales recuperados |
| **Alucinación** | Alta — puede inventar discos/artistas | Baja — responde solo con el catálogo |
| **Actualización** | Requiere re-entrenar el modelo | Actualizar los documentos indexados |
| **Coste adicional** | No | Embedding + búsqueda vectorial |

> **Lección clave:** Con RAG, cuando la información no está en el catálogo, Claude lo dice claramente ("no hay doom metal finlandés de los 90 en el catálogo") en vez de inventar respuestas plausibles.

---

## Módulos pendientes

| Módulo | Tema | Estado |
|---|---|---|
| 3 | LangChain — RAG + Tools + Agentes | siguiente |
| 4 | LlamaIndex — RAG avanzado | pendiente |
| 5 | Observabilidad con Langfuse SDK | pendiente |
| 6 | RAG avanzado (hybrid search, re-ranking) | pendiente |
| 7 | LangGraph — agentes con estado | pendiente |
| 8 | Multi-agente | pendiente |
| 9 | Memoria persistente | pendiente |
| 10 | Streaming en producción | pendiente |
| 11 | Seguridad y guardrails | pendiente |
| 12 | Testing de sistemas AI | pendiente |
| 13 | Optimización de costes | pendiente |
| 14 | Multimodal | pendiente |
| 15 | Fine-tuning (conceptual) | pendiente |
| 16 | Proyecto integrador | pendiente |

---

## Team Specializations in Enterprise AI

| Profile | What they own | Example decisions |
|---|---|---|
| **AI App Developer** | Orchestration, integration, RAG pipeline, prompting | When to use RAG vs LLM-only, prompt structure, LangChain wiring |
| **IR Specialist** | Search quality, retrieval strategies, ranking algorithms | Dense vs sparse vs hybrid, RRF constant tuning, chunking strategy |
| **ML Engineer** | Model selection, fine-tuning, embedding quality | Which embedding model fits the domain, whether to fine-tune |

---

## Approach Comparison

| | LLM solo | Embedding + ChromaDB | RAG (Embedding + ChromaDB + LLM) |
|---|---|---|---|
| **LLM usado** | Sí (Claude) | No | Sí (Claude) |
| **Búsqueda vectorial** | No | Sí | Sí |
| **Coste por query** | API call ($$) | Gratis (local) | API call ($$) |
| **Escala** | Catálogos pequeños | Millones de registros | Datasets grandes |
| **Latencia** | ~1-2s (API) | ~50ms (local) | ~1-2s |
| **Alucinación** | Alta | N/A | Baja (anclado en datos) |
