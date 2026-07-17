# Gym WhatsApp FAQ Bot (RAG)

A WhatsApp assistant that answers questions about a gym — fees, trainers, timings,
veg/non-veg diet plans, and more. A customer scans a QR code, WhatsApp opens, and the bot
replies, grounding every answer in the gym's knowledge base using **retrieval-augmented
generation (RAG)**. Built to run on **free tiers**.

## Architecture

```
Customer ─► WhatsApp ─► Twilio Sandbox ──webhook(POST)──► Flask (/whatsapp)
                                                              │
                          ┌───────────────── RAG ────────────┴───────────────┐
                          │ 1. embed the question                            │
                          │ 2. semantic search over embedded KB chunks       │  rag.py  (Chroma + on-device embeddings)
                          │ 3. return top-k relevant chunks                  │
                          └───────────────────────┬──────────────────────────┘
                                                  ▼
                                   generate answer from retrieved chunks      llm.py  (Groq LLM)
                                                  │
                          reply ◄── TwiML in the webhook response ◄──────────┘
```

**Why RAG instead of stuffing the whole document into the prompt?** Retrieval keeps the
prompt small and focused (only the chunks relevant to the question), grounds answers in real
content, and scales as the knowledge base grows — the same design used in production
question-answering systems.

| Layer | Tool | Notes |
|---|---|---|
| WhatsApp channel | **Twilio WhatsApp Sandbox** | Free; one-time "join code" per user; no Facebook account needed |
| Retrieval | **ChromaDB** + on-device embeddings (ONNX `all-MiniLM-L6-v2`) | No API key, runs locally |
| Generation | **Groq API** (`llama-3.1-8b-instant`, swappable) | Free tier |
| Backend | **Python + Flask** | |
| Hosting | **Render** free tier (see Deploy) | |

The gym's knowledge lives in **`gym_knowledge.md`** — edit that one file and the bot
re-indexes the changed sections on the next start. No code changes needed.

## Project layout

| File | Role |
|---|---|
| `rag.py` | Chunk the KB, embed, index in Chroma, retrieve top-k chunks |
| `llm.py` | Generate the answer from retrieved chunks via Groq |
| `app.py` | Flask webhook: receives Twilio messages, replies with TwiML |
| `chat_cli.py` | Terminal chat simulator for local testing (no WhatsApp) |
| `gym_knowledge.md` | The knowledge base (edit this to change what the bot knows) |
| `generate_qr.py` | Make the scannable join QR code |

## Setup

### 1. Install

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Fill in `.env`:
- `GROQ_API_KEY` — free key from <https://console.groq.com/keys>.
- `TWILIO_SANDBOX_NUMBER` and `TWILIO_JOIN_CODE` — from the Twilio setup below.

### 3. Test the bot first (no WhatsApp needed)

Chat with it in your terminal — the real RAG pipeline, with conversation memory:

```bash
python chat_cli.py
```

Or one-shot checks:

```bash
python rag.py "do you have a non-veg diet plan?"   # which sections get retrieved
python llm.py "what are the monthly fees?"         # full retrieve + generate
```

If those give grounded answers, the brain works.

## Connect WhatsApp (Twilio Sandbox)

1. Create a free account at <https://twilio.com> (email signup — **no Facebook needed**).
2. Console → **Messaging → Try it out → Send a WhatsApp message**. Note the sandbox number
   (usually `+14155238886`) and the join code (e.g. `join two-words`). Put them in `.env`.
3. Run the server and expose it:
   ```bash
   flask --app app run --port 5000
   # second terminal:
   ngrok http 5000
   ```
4. In the sandbox settings, set **"When a message comes in"** to
   `https://<your-ngrok-subdomain>.ngrok-free.app/whatsapp`, method **HTTP POST**, and save.
   (The free ngrok URL changes on every restart — re-paste it when you restart ngrok.)
5. `python generate_qr.py` → scan `gym_qr.png` → send the join message once → ask a question.

## Deploy (Render free tier)

`Procfile`, `render.yaml`, and `.python-version` are included.

1. Push to GitHub (`.env` is git-ignored — your keys stay local).
2. Render → **New → Web Service** → connect the repo (it reads `render.yaml`).
3. Add `GROQ_API_KEY` in the dashboard's **Environment** tab.
4. Point Twilio's webhook at `https://<your-app>.onrender.com/whatsapp`.

> ⚠️ Render's free tier sleeps after ~15 min idle (~50s cold start). Keep it warm with a
> free pinger ([UptimeRobot](https://uptimerobot.com)) hitting `/` every 10 minutes, so the
> webhook doesn't time out on the first message.

## Notes & limitations (MVP)

- **Twilio sandbox** requires each user to send the join code once — a sandbox limitation,
  not the bot. Removing it means a real WhatsApp number (paid Twilio or Meta Cloud API).
- **Conversation memory is in-memory** and resets on restart — fine for a demo; a real
  deploy would use Redis/DB. (Run with 1 worker so history stays consistent.)
- **Costs:** Groq free tier (~330 Q/day at this prompt size) covers a small gym at $0.

## Roadmap

- Evaluation harness scoring retrieval + answer quality against a fixed question set.
- Unit tests (retrieval, webhook parsing) + CI.
- Persistent conversation store.
- Channel swap to Meta WhatsApp Cloud API for a join-code-free public number.
