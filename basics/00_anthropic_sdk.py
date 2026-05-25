"""
Punto 0 — Anthropic SDK directo
================================
Equivalente al ChatController.java del Spring demo.
Sin framework de orquestación: llamadas directas a la API de Anthropic.

Spring AI:   client.prompt().user("...").call().content()
Python SDK:  client.messages.create(model=..., messages=[...]).content[0].text
"""

import asyncio
import os
import time

import truststore
truststore.inject_into_ssl()  # Fix Zscaler SSL — obligatorio en esta Mac

from dotenv import load_dotenv
import anthropic

load_dotenv()  # Carga ANTHROPIC_API_KEY desde .env


# ─────────────────────────────────────────────────────────────────
# 1. Hello Claude — llamada básica
# ─────────────────────────────────────────────────────────────────

def hello_claude():
    print("\n=== 1. Hello Claude ===")
    client = anthropic.Anthropic()  # Lee ANTHROPIC_API_KEY del entorno automáticamente

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        messages=[
            {"role": "user", "content": "Di 'Hola desde Python SDK' y nada más."}
        ]
    )

    # message.content es una lista de bloques. El primero es TextBlock.
    print(message.content[0].text)


# ─────────────────────────────────────────────────────────────────
# 2. Roles: system / user / assistant
# ─────────────────────────────────────────────────────────────────

def roles_demo():
    print("\n=== 2. Roles: system / user / assistant ===")
    client = anthropic.Anthropic()

    # En Anthropic SDK el system prompt va como parámetro separado (no en messages[])
    # En Spring AI: .system("...").user("...")
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        system="Eres un experto en metal extremo. Respondes siempre en español y de forma concisa.",
        messages=[
            {"role": "user", "content": "¿Qué es el death metal?"}
        ]
    )

    print(message.content[0].text)


# ─────────────────────────────────────────────────────────────────
# 3. Parámetros: model, max_tokens, temperature
# ─────────────────────────────────────────────────────────────────

def parametros_demo():
    print("\n=== 3. Parámetros: model, max_tokens, temperature ===")
    client = anthropic.Anthropic()

    # temperature=0 → determinista (igual que en Spring AI con .options(temperature=0))
    # temperature=1 → creativo
    message = client.messages.create(
        model="claude-haiku-4-5-20251001",  # Modelo más rápido y barato — ideal para demos
        max_tokens=128,
        temperature=0,  # 0 = siempre el token más probable → reproducible
        messages=[
            {"role": "user", "content": "Nombra 3 bandas de black metal noruego."}
        ]
    )

    print(f"Modelo usado: {message.model}")
    print(f"Tokens de entrada: {message.usage.input_tokens}")
    print(f"Tokens de salida: {message.usage.output_tokens}")
    print(f"Respuesta: {message.content[0].text}")


# ─────────────────────────────────────────────────────────────────
# 4. Streaming — texto token a token
# ─────────────────────────────────────────────────────────────────

def streaming_demo():
    print("\n=== 4. Streaming ===")
    client = anthropic.Anthropic()

    # En Spring AI: ChatClient con .stream()
    # En Python SDK: context manager with client.messages.stream()
    print("Respuesta en streaming: ", end="", flush=True)
    with client.messages.stream(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[
            {"role": "user", "content": "Explica qué es el blast beat en 2 frases."}
        ]
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print()  # Salto de línea al terminar


# ─────────────────────────────────────────────────────────────────
# 5. Async SDK — AsyncAnthropic
# ─────────────────────────────────────────────────────────────────

async def async_demo():
    print("\n=== 5. Async SDK ===")
    # En Java: @Async + CompletableFuture. En Python: async/await nativo.
    # Útil cuando el caller ya es async (FastAPI, LangChain async chains).
    client = anthropic.AsyncAnthropic()

    message = await client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=128,
        messages=[
            {"role": "user", "content": "¿Qué es el doom metal? Responde en una frase."}
        ]
    )

    print(f"[async] {message.content[0].text}")


# ─────────────────────────────────────────────────────────────────
# 6. Manejo de errores — APIError, RateLimitError, retry con backoff
# ─────────────────────────────────────────────────────────────────

def error_handling_demo():
    print("\n=== 6. Manejo de errores ===")
    client = anthropic.Anthropic()

    # Simular un error con API key inválida
    bad_client = anthropic.Anthropic(api_key="sk-ant-invalid-key")

    try:
        bad_client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=16,
            messages=[{"role": "user", "content": "test"}]
        )
    except anthropic.AuthenticationError as e:
        print(f"AuthenticationError capturado: {e.status_code}")

    # Retry con backoff exponencial — patrón estándar para RateLimitError
    def call_with_retry(prompt: str, max_retries: int = 3) -> str:
        for attempt in range(max_retries):
            try:
                msg = client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=64,
                    messages=[{"role": "user", "content": prompt}]
                )
                return msg.content[0].text
            except anthropic.RateLimitError:
                wait = 2 ** attempt  # 1s, 2s, 4s
                print(f"Rate limit. Reintentando en {wait}s...")
                time.sleep(wait)
            except anthropic.APIError as e:
                print(f"APIError {e.status_code}: {e.message}")
                raise
        raise RuntimeError("Max retries alcanzado")

    result = call_with_retry("Di 'retry funcionó'")
    print(f"Con retry: {result}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    hello_claude()
    roles_demo()
    parametros_demo()
    streaming_demo()
    asyncio.run(async_demo())
    error_handling_demo()

    print("\n✓ Punto 0 completado — Anthropic SDK directo")
