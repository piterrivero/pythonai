"""
Punto 1 — Prompting avanzado
==============================
Los mismos patrones del Spring demo, ahora en Python puro.

Spring demo → Python equivalente:
  system prompt      @SystemPrompt / .system("...")     → parámetro system=
  structured output  Spring AI JSON Schema              → json.loads() + Pydantic
  few-shot           ejemplos en el prompt              → igual, solo Python strings
  chain of thought   "razona paso a paso"               → igual
  prompt templates   archivos .st + StringTemplate      → Jinja2
  prompt management  Langfuse UI + prompt API           → langfuse.get_prompt()
"""

import json
import os

import truststore
truststore.inject_into_ssl()

from dotenv import load_dotenv
import anthropic
from jinja2 import Template
from pydantic import BaseModel
from typing import Optional

load_dotenv()

client = anthropic.Anthropic()


# ─────────────────────────────────────────────────────────────────
# 1. System prompt
# ─────────────────────────────────────────────────────────────────

def system_prompt_demo():
    print("\n=== 1. System prompt ===")

    # En Spring AI: client.prompt().system("...").user("...").call()
    # En Python SDK: parámetro system= separado de messages[]
    # El system prompt define el rol y las reglas permanentes del asistente.
    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        system=(
            "Eres un crítico de metal extremo con 30 años de experiencia. "
            "Respondes siempre en español. Eres directo y usas terminología técnica del género. "
            "Nunca recomiendas bandas mainstream."
        ),
        messages=[
            {"role": "user", "content": "Recomiéndame un disco de death metal técnico."}
        ]
    )

    print(message.content[0].text)


# ─────────────────────────────────────────────────────────────────
# 2. Structured output — JSON + Pydantic
# ─────────────────────────────────────────────────────────────────

# Pydantic model — equivalente a la clase Java DiscRecommendation del Spring demo
class DiscRecommendation(BaseModel):
    title: str
    band: str
    year: int
    genre: str
    reason: str


class RecommendationList(BaseModel):
    recommendations: list[DiscRecommendation]


def structured_output_demo():
    print("\n=== 2. Structured output ===")

    # En Spring AI: .outputConverter(new BeanOutputConverter<>(...)) → JSON Schema automático
    # En Python: pedimos JSON en el prompt y usamos Pydantic para validar/deserializar

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        system="Eres un experto en metal extremo. Respondes SIEMPRE en JSON válido, sin texto adicional.",
        messages=[
            {
                "role": "user",
                "content": (
                    "Recomiéndame 2 discos de black metal. "
                    "Responde con este JSON exacto:\n"
                    '{"recommendations": [{"title": "...", "band": "...", "year": 0, "genre": "...", "reason": "..."}]}'
                )
            }
        ]
    )

    raw = message.content[0].text
    print(f"Raw JSON: {raw[:80]}...")

    # Claude a veces envuelve el JSON en ```json ... ``` — hay que limpiar antes de parsear
    # En Spring AI, BeanOutputConverter hace esta limpieza automáticamente
    if raw.startswith("```"):
        raw = raw.split("```")[1]          # quita el bloque de apertura
        if raw.startswith("json"):
            raw = raw[4:]                  # quita "json" del marcador de lenguaje
        raw = raw.strip()

    # Deserializar y validar con Pydantic — equivalente a BeanOutputConverter en Spring
    result = RecommendationList.model_validate_json(raw)

    for disc in result.recommendations:
        print(f"  → {disc.band} — {disc.title} ({disc.year}) [{disc.genre}]")
        print(f"     {disc.reason}")


# ─────────────────────────────────────────────────────────────────
# 3. Few-shot prompting
# ─────────────────────────────────────────────────────────────────

def few_shot_demo():
    print("\n=== 3. Few-shot prompting ===")

    # Incluir ejemplos input→output en el prompt para que el modelo aprenda el formato.
    # En Spring demo: se incluían ejemplos directamente en el system prompt o user message.
    # Aquí usamos el historial messages[] para simular ejemplos anteriores.

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=128,
        system="Eres un crítico de metal. Describes discos en una línea con el estilo de los ejemplos.",
        messages=[
            # Ejemplo 1
            {"role": "user", "content": "Describe: Mayhem — De Mysteriis Dom Sathanas"},
            {"role": "assistant", "content": "🔥 Black metal noruego puro — crudo, oscuro, histórico. Obligatorio."},
            # Ejemplo 2
            {"role": "user", "content": "Describe: Death — Symbolic"},
            {"role": "assistant", "content": "⚡ Death metal técnico en su cima — Chuck Schuldiner en estado de gracia."},
            # Query real
            {"role": "user", "content": "Describe: Opeth — Blackwater Park"}
        ]
    )

    print(message.content[0].text)


# ─────────────────────────────────────────────────────────────────
# 4. Chain of Thought
# ─────────────────────────────────────────────────────────────────

def chain_of_thought_demo():
    print("\n=== 4. Chain of Thought ===")

    # Pedir razonamiento explícito antes de la respuesta final.
    # En Spring demo: se usaba PASO1 / PASO2 / PASO3 en el prompt.
    # El modelo razona en voz alta → menos alucinaciones en tareas complejas.

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": (
                    "Quiero empezar a escuchar death metal pero vengo del rock clásico. "
                    "Razona paso a paso:\n"
                    "PASO 1: ¿Qué características del rock clásico puedo usar como puente?\n"
                    "PASO 2: ¿Qué subgénero de death metal sería más accesible para mí?\n"
                    "PASO 3: ¿Cuál es tu recomendación final y por qué?\n"
                )
            }
        ]
    )

    print(message.content[0].text)


# ─────────────────────────────────────────────────────────────────
# 5. Prompt templates con Jinja2
# ─────────────────────────────────────────────────────────────────

def jinja2_templates_demo():
    print("\n=== 5. Prompt templates con Jinja2 ===")

    # En Spring AI: archivos .st con StringTemplate, variables con {variable}
    # En Python: Jinja2 con variables {{ variable }} — el estándar del sector

    # Template inline (en producción estaría en un archivo .j2)
    template_str = """Eres un experto en {{ genre }}.

El usuario busca discos con estas características:
- Género: {{ genre }}
- País de origen: {{ country }}
- Década: {{ decade }}s
- Máximo {{ max_results }} recomendaciones

Responde en español con una lista numerada."""

    template = Template(template_str)

    prompt = template.render(
        genre="black metal",
        country="Noruega",
        decade=1990,
        max_results=3
    )

    print(f"Prompt renderizado:\n{prompt}\n")

    message = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}]
    )

    print(message.content[0].text)


# ─────────────────────────────────────────────────────────────────
# 6. Prompt management con Langfuse
# ─────────────────────────────────────────────────────────────────

def langfuse_prompt_demo():
    print("\n=== 6. Prompt management con Langfuse ===")

    # En Spring demo: LangfuseService.getPrompt() vía REST manual
    # En Python: SDK oficial — langfuse.get_prompt() hace todo automáticamente

    # Langfuse SDK lee LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST del entorno
    try:
        from langfuse import Langfuse
        langfuse = Langfuse()

        # Intenta obtener el prompt "music-recommend" que existe en el proyecto Spring
        # Si no está en Langfuse, usamos el fallback local
        prompt_obj = langfuse.get_prompt("music-recommend")

        # compile() reemplaza las variables — Langfuse usa {{variable}} (dobles llaves)
        prompt_text = prompt_obj.compile(genre="thrash metal", max_results="2")
        print(f"[Langfuse] Prompt obtenido: {prompt_text[:80]}...")

        message = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt_text}]
        )
        print(message.content[0].text)

    except Exception as e:
        # Fallback local si Langfuse no está disponible o el prompt no existe
        print(f"[Langfuse no disponible: {e}]")
        print("[Usando fallback local...]")

        fallback_template = Template(
            "Recomiéndame {{ max_results }} discos de {{ genre }}. Responde en español."
        )
        prompt_text = fallback_template.render(genre="thrash metal", max_results=2)

        message = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            messages=[{"role": "user", "content": prompt_text}]
        )
        print(message.content[0].text)


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    system_prompt_demo()
    structured_output_demo()
    few_shot_demo()
    chain_of_thought_demo()
    jinja2_templates_demo()
    langfuse_prompt_demo()

    print("\n✓ Punto 1 completado — Prompting avanzado")
