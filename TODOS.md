# Python AI — From Python Expert to AI Engineer

> Punto de partida: dominas Python enterprise (FastAPI, SQLAlchemy, Pydantic, async).
> Ya construiste los mismos patrones en Java/Spring — aquí los replicas y amplías en Python.
> Referencia constante: `../claude-spring-demo` — "esto es lo que hicimos en Spring, ahora en Python".

---

## 0. Base: Anthropic SDK directo

> Equivalente al `ChatController` del proyecto Spring — llamada directa sin framework de orquestación.

- [x] **Instalar SDK** — `pip install anthropic`
- [x] **Hello Claude** — llamada básica con `client.messages.create()`
- [x] **API key desde entorno** — `ANTHROPIC_API_KEY` nunca hardcodeada
- [x] **Roles: user / assistant / system** — equivalente a lo que ya conoces
- [x] **Parámetros** — `model`, `max_tokens`, `temperature`
- [x] **Streaming** — `with client.messages.stream(...) as stream:` — texto token a token en tiempo real
- [x] **Async SDK** — `AsyncAnthropic` + `await client.messages.create()`
- [x] **Manejo de errores** — `anthropic.APIError`, `anthropic.RateLimitError`, retry con backoff

---

## 1. Prompting avanzado

> Exactamente los mismos patrones del Spring demo, ahora en Python puro.

- [ ] **System prompt** — `{"role": "system", "content": "..."}` o parámetro `system=` en Anthropic SDK
- [ ] **Structured output** — forzar JSON en respuesta; parsear con `json.loads()` o Pydantic `.model_validate_json()`
- [ ] **Few-shot prompting** — incluir ejemplos input→output en el prompt
- [ ] **Chain of Thought** — pedir razonamiento explícito paso a paso antes de responder
- [ ] **Prompt templates** — Jinja2 para templates con variables (equivalente a los `.st` files de Spring AI)
- [ ] **Prompt management** — Langfuse SDK Python (`langfuse` package) — gestionar prompts desde UI con fallback local

---

## 2. RAG — Retrieval Augmented Generation

> Replicar el pipeline completo del Spring demo: indexing + query.

- [ ] **Embeddings con Anthropic** — `client.embeddings.create()` (o `voyage-ai` para embeddings de mayor calidad)
- [ ] **Embeddings locales** — `sentence-transformers` con `all-MiniLM-L6-v2` (mismo modelo que Spring)
- [ ] **pgvector con Python** — `pip install pgvector psycopg2`; insertar y consultar vectores
- [ ] **ChromaDB** — vector store in-memory/local, ideal para prototipos rápidos sin PostgreSQL
- [ ] **FAISS** — librería de búsqueda vectorial de Meta, muy rápida, sin servidor
- [ ] **Pipeline RAG manual** — embed query → similarity search → build prompt → Claude genera
- [ ] **Comparación: ChromaDB vs pgvector vs FAISS** — cuándo usar cada uno

---

## 3. LangChain

> El framework de orquestación estándar del sector. Equivalente a Spring AI pero más maduro y con más integraciones.

### Conceptos core
- [ ] **Instalar** — `pip install langchain langchain-anthropic langchain-community`
- [ ] **ChatAnthropic** — wrapper de Claude en LangChain (equivalente a `ChatClient` en Spring AI)
- [ ] **PromptTemplate** — templates con variables (equivalente a `PromptTemplate` de Spring AI)
- [ ] **Chains** — `prompt | llm | output_parser` — el pipe operator encadena componentes
- [ ] **Output parsers** — `JsonOutputParser`, `PydanticOutputParser` para structured output
- [ ] **LCEL (LangChain Expression Language)** — sintaxis `|` para componer chains de forma declarativa

### RAG con LangChain
- [ ] **Document loaders** — `PyPDFLoader`, `CSVLoader`, `WebBaseLoader` — carga documentos de cualquier fuente
- [ ] **Text splitters** — `RecursiveCharacterTextSplitter` con chunk_size y overlap (equivalente a lo que hicimos manual)
- [ ] **Vectorstores** — `Chroma`, `PGVector`, `FAISS` — abstracción unificada para cualquier vector DB
- [ ] **Retrievers** — `.as_retriever(search_kwargs={"k": 5})` — extrae top-K documentos relevantes
- [ ] **RetrievalQA / RAG chain** — pipeline completo en una sola cadena

### Herramientas y agentes
- [ ] **@tool decorator** — equivalente a `@Tool` de Spring AI; función Python → herramienta para el LLM
- [ ] **Tool con Pydantic schema** — definir input schema con `args_schema: Type[BaseModel]`
- [ ] **`create_tool_calling_agent`** — agente que usa tools via function calling de Claude
- [ ] **AgentExecutor** — ejecuta el loop agentico automáticamente (equivalente al ChatClient con `.tools()` en Spring)

### Memoria
- [ ] **ConversationBufferMemory** — historial completo en memoria (short-term, in-context)
- [ ] **ConversationSummaryMemory** — resume el historial para no exceder context window
- [ ] **VectorStoreMemory** — embeddings de interacciones pasadas, recuperar por similitud
- [ ] **Persistencia** — guardar/cargar historial desde BD o fichero

---

## 4. LlamaIndex

> Especializado en RAG avanzado. Mejor que LangChain para pipelines de indexing y retrieval complejos.

- [ ] **Instalar** — `pip install llama-index llama-index-llms-anthropic`
- [ ] **SimpleDirectoryReader** — carga todos los documentos de una carpeta automáticamente
- [ ] **VectorStoreIndex** — indexa documentos y crea vector store en un paso
- [ ] **QueryEngine** — interfaz de alto nivel para RAG: `index.as_query_engine().query("...")`
- [ ] **Node parsers** — control preciso sobre chunking: `SentenceSplitter`, `SemanticSplitter`
- [ ] **Retrievers** — `VectorIndexRetriever`, `BM25Retriever`, `HybridRetriever`
- [ ] **Re-ranking** — `LLMRerank`, `SentenceTransformerRerank` — equivalente al `ReRankingService` de Spring
- [ ] **Response synthesizers** — cómo combinar múltiples chunks en una respuesta coherente
- [ ] **Metadata filtering** — filtrar por metadatos además de similitud vectorial

---

## 5. Observabilidad con Langfuse

> Replicar la integración que construimos manualmente en Spring, ahora con el SDK Python oficial.

- [ ] **Instalar** — `pip install langfuse`
- [ ] **SDK Python** — `Langfuse(public_key=..., secret_key=..., host=...)`
- [ ] **Tracing básico** — `@observe` decorator sobre funciones (mucho más simple que el ThreadLocal manual de Java)
- [ ] **Tracing con LangChain** — `CallbackHandler` de Langfuse — cero código extra, se engancha automáticamente
- [ ] **Tracing con LlamaIndex** — `LlamaIndexInstrumentor` — mismo patrón
- [ ] **Spans manuales** — `with langfuse.span(name="mi-span"):` para control granular
- [ ] **Token counting** — automático con el SDK; no hay que parsear `ChatResponse` manualmente
- [ ] **Scores** — `langfuse.score(trace_id=..., name="relevance", value=4.5)`
- [ ] **Prompt management** — `langfuse.get_prompt("music-recommend")` — mismos prompts que el proyecto Spring
- [ ] **Comparar traces** — en la UI ver el mismo prompt ejecutado desde Spring vs Python

---

## 6. RAG Avanzado

> Los mismos patrones del Spring demo, implementados en Python.

- [ ] **Hybrid search** — `langchain_community.retrievers.BM25Retriever` + vector retriever + `EnsembleRetriever` (fusiona con RRF automáticamente)
- [ ] **Re-ranking** — `langchain.retrievers.ContextualCompressionRetriever` + `CohereRerank` o `LLMChainFilter`
- [ ] **HyDE (Hypothetical Document Embeddings)** — generar respuesta hipotética con el LLM, vectorizarla, buscar por ella en vez de por la query original; mejora recall en búsquedas abstractas
- [ ] **Multi-vector** — indexar el mismo documento de varias formas: resumen + chunks originales; `MultiVectorRetriever` de LangChain
- [ ] **Parent-child chunking** — chunks pequeños para retrieval preciso, chunks padre para contexto completo
- [ ] **Self-query retriever** — el LLM genera automáticamente el filtro de metadatos a partir de la query en lenguaje natural

---

## 7. LangGraph — Agentes con estado

> El salto conceptual siguiente al agentic loop simple. LangGraph modela el agente como un grafo de nodos.

- [ ] **Instalar** — `pip install langgraph`
- [ ] **Grafo básico** — nodos (funciones), edges (transiciones), `StateGraph`
- [ ] **State** — diccionario tipado con `TypedDict` que fluye entre nodos (equivalente a un contexto compartido)
- [ ] **Conditional edges** — bifurcaciones según el estado (el agente decide qué nodo ejecutar siguiente)
- [ ] **Ciclos** — el grafo puede volver a un nodo anterior (loop hasta completar la tarea)
- [ ] **Checkpointing** — persistir estado del grafo para reanudar flujos interrumpidos
- [ ] **ReAct pattern** — nodo Reason + nodo Act en ciclo: el patrón estándar de agentes modernos
- [ ] **Human-in-the-loop** — pausar el grafo esperando aprobación humana antes de ejecutar una acción

---

## 8. Multi-agente

- [ ] **Orchestrator + subagentes** — un agente coordinator que delega subtareas a agentes especializados
- [ ] **Comunicación entre agentes** — via herramientas: un agente expone una función que otro agente llama
- [ ] **Paralelización** — `asyncio.gather()` para ejecutar subagentes en paralelo
- [ ] **CrewAI** — `pip install crewai`; framework de alto nivel para equipos de agentes con roles definidos
- [ ] **AutoGen** — framework de Microsoft para conversaciones multi-agente

---

## 9. Memoria persistente en agentes

> Extender el agentic loop con memoria que sobrevive entre sesiones.

- [ ] **Short-term** — historial de mensajes en la request actual (ya cubierto en LangChain memoria)
- [ ] **Long-term con vectores** — embeddings de interacciones pasadas en pgvector; recuperar las relevantes al inicio de cada sesión
- [ ] **Resumen rodante** — al superar N tokens, comprimir historial antiguo en resumen y descartar mensajes originales
- [ ] **Mem0** — `pip install mem0ai`; abstracción de memoria para agentes con persistencia automática

---

## 10. Streaming en producción

> Imprescindible en chatbots y cualquier UI que muestre respuestas en tiempo real.

- [ ] **Streaming básico** — Anthropic SDK: `with client.messages.stream() as stream: for text in stream.text_stream:`
- [ ] **Streaming con FastAPI** — `StreamingResponse` + `async generator`
- [ ] **Server-Sent Events (SSE)** — `text/event-stream`; el cliente recibe tokens según llegan
- [ ] **Streaming con LangChain** — `.stream()` en vez de `.invoke()`; `astream()` para async
- [ ] **Backpressure** — gestionar cliente lento que no consume el stream a tiempo

---

## 11. Seguridad y guardrails

- [ ] **Prompt injection** — detectar inputs de usuario que intentan sobrescribir el system prompt
  - Estrategia: validar input, separar claramente user data de instrucciones, usar `<user_input>` tags
- [ ] **PII detection** — `presidio-analyzer` (Microsoft) para detectar nombres, emails, tarjetas en texto
- [ ] **PII redaction** — `presidio-anonymizer` para enmascarar antes de enviar al modelo
- [ ] **Output validation** — verificar que la respuesta cumple reglas de negocio antes de devolver al cliente
- [ ] **Content moderation** — Claude Moderation API o prompt dedicado para clasificar riesgo del output
- [ ] **Rate limiting por usuario** — `slowapi` en FastAPI (equivalente a rate limiting en API Gateway)

---

## 12. Testing de sistemas AI

> Los sistemas AI son no-deterministas — testear requiere estrategias específicas.

- [ ] **Mock del LLM** — `unittest.mock.patch` sobre `client.messages.create` para tests deterministas
- [ ] **LangChain fake LLM** — `FakeListLLM` para devolver respuestas predefinidas en tests
- [ ] **Snapshot testing de prompts** — guardar el prompt renderizado y detectar cambios no intencionados
- [ ] **Eval pipeline** — suite de queries de referencia + LLM-as-judge; ejecutar en CI/CD
- [ ] **RAGAS** — `pip install ragas`; métricas automáticas para RAG: faithfulness, answer relevancy, context recall
- [ ] **A/B testing de prompts** — comparar métricas entre versiones de prompt en producción via Langfuse

---

## 13. Optimización de costes

- [ ] **Prompt caching** — Anthropic soporta `cache_control` en mensajes; reutiliza prefijos del prompt (hasta 90% de ahorro en llamadas repetitivas con system prompt largo)
- [ ] **Model routing** — usar `claude-haiku` por defecto, escalar a `claude-sonnet` solo cuando necesario
- [ ] **Semantic caching** — cachear respuestas a preguntas semánticamente similares con `GPTCache` o implementación custom
- [ ] **Batch API** — Anthropic Batch API para procesar miles de requests a mitad de precio (asíncrono, no tiempo real)
- [ ] **Token counting antes de enviar** — `client.beta.messages.count_tokens()` para estimar coste sin gastar

---

## 14. Multimodal

- [ ] **Claude Vision** — enviar imagen en base64 o URL: `{"type": "image", "source": {"type": "base64", ...}}`
- [ ] **PDF / documentos** — `pypdf2` o `pdfplumber` para extraer texto; `unstructured` para documentos complejos
- [ ] **OCR** — `pytesseract` para imágenes con texto; `Claude Vision` directamente para documentos escaneados
- [ ] **Análisis de diagramas** — enviar screenshot a Claude y pedir extracción de datos estructurados

---

## 15. Fine-tuning (conceptual)

> No es necesario implementarlo, pero sí entender cuándo y por qué.

- [ ] **Fine-tuning vs prompting** — regla: agotar prompting + RAG primero; fine-tune solo para estilo muy específico o latencia mínima
- [ ] **Cuándo fine-tunear** — necesitas respuestas en formato muy específico que el prompting no logra consistentemente; o el model base no conoce terminología del dominio
- [ ] **LoRA / PEFT** — adaptar modelos grandes con pocos recursos; `peft` library de Hugging Face
- [ ] **Preparación de dataset** — pares `(prompt, completion)` en JSONL; calidad >> cantidad
- [ ] **RLHF básico** — cómo los modelos aprenden de preferencias humanas; por qué Claude responde como responde
- [ ] **Hugging Face Hub** — repositorio de modelos pre-entrenados; `transformers` library

---

## 16. Proyecto integrador

> Replicar el `claude-spring-demo` completo en Python, luego extenderlo con lo que Spring no pudo.

- [ ] **FastAPI + mismos endpoints** — `/chat`, `/recommend`, `/recommend/structured`, `/recommend/fewshot`, `/recommend/cot`, `/recommend/hybrid`, `/recommend/reranked`, `/agent`
- [ ] **Mismo dataset** — reutilizar `metal_discs.csv` y pgvector del proyecto Spring
- [ ] **LangChain o LlamaIndex** para el pipeline RAG (elegir uno y razonar el porqué)
- [ ] **LangGraph** para el agente (vs el loop automático de Spring AI)
- [ ] **Langfuse SDK** para tracing — comparar con el proyecto Spring en la misma UI
- [ ] **Streaming** en al menos un endpoint
- [ ] **Prompt caching** — implementar lo que Spring AI no pudo
- [ ] **Tests con pytest** — al menos mocks del LLM y un eval básico

---

## Orden sugerido de aprendizaje

```
✅ 0. Python enterprise dominado           ← prerequisito (ver python/TODOS.md)

→  1. Anthropic SDK directo               ← anclar al Spring ChatController ya conocido
→  2. Prompting avanzado en Python        ← mismos patrones, diferente sintaxis
→  3. RAG manual                          ← entender el pipeline sin magia de framework
→  4. LangChain — RAG + Tools             ← el framework del sector; muchas analogías con Spring AI
→  5. Langfuse SDK Python                 ← tracing más sencillo que en Spring (tiene SDK)
→  6. LangGraph                           ← agentes con estado; el salto conceptual siguiente
→  7. RAG avanzado (hybrid, reranking)    ← ya lo conoces conceptualmente, aquí la versión Python
→  8. Seguridad + Streaming               ← producción real
→  9. Proyecto integrador                 ← todo junto, comparar con Spring demo
→ 10. Fine-tuning conceptual              ← completar el mapa del ecosistema
```
