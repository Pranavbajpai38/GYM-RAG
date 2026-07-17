"""Flask webhook for the gym WhatsApp bot — Twilio WhatsApp Sandbox.

Twilio POSTs an incoming WhatsApp message here (form-encoded); we build the conversation,
retrieve relevant KB chunks, generate an answer, and reply with TwiML (the reply is the
HTTP response body — no separate outbound API call needed).

Flow per message: parse -> retrieve relevant KB chunks (rag) -> generate (llm) -> TwiML.
Conversation history is in-memory and per-process (lost on restart) — fine for an MVP; a
real deploy would use Redis or a DB.
"""

import os
from collections import defaultdict

from dotenv import load_dotenv
from flask import Flask, request
from twilio.request_validator import RequestValidator
from twilio.twiml.messaging_response import MessagingResponse

import llm
import rag

load_dotenv()

app = Flask(__name__)

# In-memory conversation store: {whatsapp_number: [ {role, content}, ... ]}.
_history: dict[str, list[dict]] = defaultdict(list)
MAX_TURNS = 6  # keep last 6 messages (3 user + 3 assistant) per customer

# Numbers we've already greeted (in-memory; resets on restart, like history).
_welcomed: set[str] = set()
WELCOME = (
    f"👋 Welcome to {llm.GYM_NAME}! I'm the virtual assistant here. "
    "Ask me anything about fees, timings, trainers, classes, or diet plans — "
    "veg and non-veg."
)

# Bare greetings the welcome already covers — don't generate a second greeting for these.
_GREETINGS = {
    "hi", "hii", "hiii", "hello", "helo", "hey", "heyy", "yo", "hola", "namaste",
    "hi there", "hello there", "start", "good morning", "good afternoon", "good evening",
}


def _is_greeting(text: str) -> bool:
    return text.lower().strip(" .!,?") in _GREETINGS

TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
_validator = RequestValidator(TWILIO_AUTH_TOKEN) if TWILIO_AUTH_TOKEN else None

# Build the vector index at startup so the first customer message isn't slow.
try:
    rag.warmup()
except Exception:
    app.logger.exception("RAG warmup failed at startup")


@app.get("/")
def health():
    return {"status": "ok", "model": llm.MODEL}


@app.post("/whatsapp")
def whatsapp():
    # Optional: verify the request really came from Twilio.
    if _validator is not None:
        signature = request.headers.get("X-Twilio-Signature", "")
        if not _validator.validate(request.url, request.form.to_dict(), signature):
            return "Invalid signature", 403

    sender = request.form.get("From", "")
    body = (request.form.get("Body") or "").strip()

    resp = MessagingResponse()

    # Greet a number the first time we see it (separate WhatsApp bubble).
    greeted = False
    if sender and sender not in _welcomed:
        _welcomed.add(sender)
        resp.message(WELCOME)
        greeted = True

    # A bare greeting (or empty) needs no LLM answer — the welcome covers it.
    if not body or _is_greeting(body):
        if not greeted:
            resp.message("Ask me anything about the gym — fees, timings, trainers, diet plans.")
        return str(resp)

    convo = _history[sender]
    convo.append({"role": "user", "content": body})

    try:
        chunks = rag.retrieve(body)
        answer = llm.get_answer(convo, chunks)
    except Exception:  # don't leak a stack trace to the customer
        app.logger.exception("Failed to generate answer")
        convo.pop()  # don't keep the unanswered turn
        resp.message("Sorry, I had a hiccup. Please try again in a moment.")
        return str(resp)

    convo.append({"role": "assistant", "content": answer})
    del convo[:-MAX_TURNS]  # trim history

    resp.message(answer)
    return str(resp)


if __name__ == "__main__":
    app.run(port=5000, debug=True)
