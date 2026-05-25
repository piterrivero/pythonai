# Python AI — Contexto del proyecto

## Quién es Pedro

Desarrollador Backend Java/Spring que ha completado el track **Python from Zero to Enterprise Hero** (24 puntos, ver `../python/CLAUDE.md`). Domina Python enterprise: FastAPI, SQLAlchemy, Pydantic, async/await, testing con pytest, Docker, patrones de diseño. No tiene experiencia previa con librerías de AI en Python.

**Objetivo de este track:** evolucionar hacia un perfil AI Developer / AI Engineer dominando las herramientas estándar del sector en Python.

**Cómo aprende:**
- Teoría con analogía a lo que ya sabe (Spring AI / Java / proyecto Spring demo)
- Archivo de ejemplos ejecutable → ejecutar → commit → siguiente punto
- Preguntas conceptuales entre puntos — responder antes de continuar
- Un archivo por punto del TODOS.md
- No avanzar sin confirmación

---

## Metodología de trabajo

1. Explicar el concepto con analogía al Spring demo o Java
2. Crear `basics/NN_nombre.py` con ejemplos ejecutables
3. Ejecutar: `source .venv/bin/activate && python basics/NN_nombre.py`
4. Actualizar `TODOS.md` marcando ítems completados con `[x]`
5. Actualizar `CLAUDE.md` con conceptos explicados y decisiones tomadas
6. Commit con mensaje `feat(punto-N): descripción`
7. Pasar al siguiente punto

---

## Contexto técnico previo (proyecto Spring demo)

Pedro ya construyó en Java/Spring todos estos patrones — son la referencia constante:

| Concepto | Spring demo | Python AI (este track) |
|---|---|---|
| Llamada a Claude | `ChatClient.prompt().call()` | `anthropic.Anthropic().messages.create()` |
| Structured output | Spring AI JSON Schema + deserialización | `json.loads()` + Pydantic `.model_validate_json()` |
| Tool use | `@Tool` en métodos Java | Function definitions JSON + agentic loop |
| RAG | `VectorStore` pgvector + `all-MiniLM-L6-v2` | `sentence-transformers` + pgvector |
| Hybrid search | dense + keyword + RRF (SQL manual) | LangChain `EnsembleRetriever` o manual |
| Re-ranking | LLM puntúa candidatos 1-10 | `LLMRerank` o manual |
| Tracing | Langfuse manual vía REST + ThreadLocal | `@observe` decorator o `CallbackHandler` |
| Prompts | Ficheros `.st` + Langfuse UI | Jinja2 + Langfuse SDK Python |

**Lecciones del Spring demo relevantes para Python:**
- La descripción del tool es lo único que el LLM lee para decidir — redactar bien
- Langfuse solo sirve prompts con label `production`, no `latest`
- Langfuse usa `{{variable}}` (dobles llaves), hay que convertir a `{variable}` para Python f-strings
- Token counting requiere acceder a `.usage` en la respuesta, no al contenido directamente
- ThreadLocal en Java ≈ `contextvars.ContextVar` en Python async

---

## Entorno

- Python 3.14.5 vía Homebrew (`/opt/homebrew/bin/python3`)
- `.venv/` en la raíz del proyecto
- Activar siempre: `source .venv/bin/activate`

### ⚠️ Fix obligatorio: Zscaler SSL

**En esta Mac hay Zscaler (proxy corporativo)**. Cualquier llamada HTTPS — incluyendo las llamadas a la API de Anthropic — falla con `CERTIFICATE_VERIFY_FAILED` sin este fix.

**Añadir al inicio de CUALQUIER script que haga llamadas HTTPS:**

```python
import truststore
truststore.inject_into_ssl()
```

**Y en `requirements.txt`:**
```
truststore>=0.10.0
```

Esto usa el keychain de macOS que ya confía en el certificado de Zscaler. Sin esto, `anthropic`, `httpx`, `requests` y cualquier SDK que haga requests falla.

---

## Infraestructura compartida con el proyecto Spring

El proyecto Spring tiene un Docker Compose con PostgreSQL + pgvector + Langfuse:

```bash
cd ../claude-spring-demo
docker compose up -d   # PostgreSQL :5432, Langfuse :3000
```

Variables de entorno necesarias (en `.env`):
```
ANTHROPIC_API_KEY=sk-ant-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000
```

---

## Estructura de archivos

```
pythonai/
├── CLAUDE.md               ← este archivo
├── TODOS.md                ← checklist de progreso
├── README.md
├── .env                    ← API keys (gitignored)
├── .env.example
├── requirements.txt
└── basics/
    ├── 00_anthropic_sdk.py     ← punto 0
    ├── 01_prompting.py         ← punto 1
    └── (siguientes...)
```

---

## Progreso actual

| Punto | Tema | Estado |
|-------|------|--------|
| 0 | Anthropic SDK directo | ⏳ siguiente |
| 1 | Prompting avanzado | pendiente |
| 2 | RAG manual | pendiente |
| 3 | LangChain | pendiente |
| 4 | LlamaIndex | pendiente |
| 5 | Observabilidad con Langfuse | pendiente |
| 6 | RAG avanzado | pendiente |
| 7 | LangGraph | pendiente |
| 8 | Multi-agente | pendiente |
| 9 | Memoria persistente | pendiente |
| 10 | Streaming en producción | pendiente |
| 11 | Seguridad y guardrails | pendiente |
| 12 | Testing de sistemas AI | pendiente |
| 13 | Optimización de costes | pendiente |
| 14 | Multimodal | pendiente |
| 15 | Fine-tuning (conceptual) | pendiente |

---

## Conceptos clave explicados (se irán añadiendo)

*(Se añadirán aquí las preguntas y respuestas importantes durante el aprendizaje)*

---

## Decisiones tomadas

- Mismo estilo que `../python/`: un archivo por punto, ejecutable, con commit atómico
- El proyecto integrador va en `../pythonproject/` — este track es solo aprendizaje
- Infraestructura Docker reutilizada del Spring demo — no duplicar PostgreSQL/Langfuse
- `truststore` es obligatorio en este entorno — ya en requirements.txt desde el primer punto
