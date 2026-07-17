"""Groq-backed answer generation for the gym WhatsApp bot.

This is the *generation* half of the RAG pipeline: it receives the chunks that `rag.py`
retrieved for the user's question and asks Groq to answer using only those. Keeping the
context small (retrieved chunks, not the whole document) is the point of RAG — it scales
as the knowledge base grows and keeps answers grounded.
"""

import os

from dotenv import load_dotenv
from groq import Groq

# Load .env so module-level config and the API key are available regardless of import order.
load_dotenv()

# Both models are free on Groq. 8b-instant is small + fast; swap to the 70b for higher
# quality. Override via the GROQ_MODEL env var without touching code.
MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GYM_NAME = os.getenv("GYM_NAME", "the gym")
GYM_PHONE = os.getenv("GYM_PHONE", "")

# Lazily created so the app can boot (health checks, etc.) without a key, and only fails
# when an answer is actually requested. Reads GROQ_API_KEY from the environment.
_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq()
    return _client


def _system_prompt(context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks) if context_chunks else "(no relevant info found)"
    fallback = (
        f"say you'll have a trainer follow up and share the gym's phone number ({GYM_PHONE})."
        if GYM_PHONE
        else "say you'll have a trainer follow up and ask them to call the gym."
    )
    return (
        f"You are the friendly WhatsApp assistant for {GYM_NAME}. "
        "Answer the customer's question using ONLY the gym information in the context below. "
        "Keep replies short and conversational — this is WhatsApp, so 1-4 sentences is ideal. "
        "Answer the question directly: do not open with a greeting like 'Hi', 'Hello', or "
        "'Welcome', do not introduce yourself, and do not add a 'how can I help' sign-off. "
        "Use simple language. If the context does not contain the answer, do not make anything "
        f"up: {fallback} "
        "Do not discuss anything unrelated to the gym.\n\n"
        "=== RETRIEVED GYM INFORMATION ===\n"
        f"{context}\n"
        "=== END RETRIEVED GYM INFORMATION ==="
    )


def get_answer(history: list[dict], context_chunks: list[str]) -> str:
    """Generate a reply grounded in the retrieved context.

    `history` is a list of {"role": "user"|"assistant", "content": str} for this customer,
    oldest first, with the newest user message last. `context_chunks` are the chunks
    `rag.retrieve()` returned for the latest question.
    """
    messages = [{"role": "system", "content": _system_prompt(context_chunks)}]
    messages.extend(history)

    completion = _get_client().chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=500,
        temperature=0.3,
    )
    return completion.choices[0].message.content.strip()


if __name__ == "__main__":
    # End-to-end smoke test (retrieval + generation):
    #   python llm.py "what are the gym fees?"
    import sys

    import rag

    question = sys.argv[1] if len(sys.argv) > 1 else "What are the gym fees?"
    chunks = rag.retrieve(question)
    print(f"Q: {question}")
    print(f"Retrieved sections: {[c.splitlines()[0] for c in chunks]}\n")
    print(f"A: {get_answer([{'role': 'user', 'content': question}], chunks)}")
