"""Terminal simulator for the gym bot — chat with it without WhatsApp or Meta.

Runs the exact pipeline app.py uses (rag.retrieve -> llm.get_answer) with the same
multi-turn history handling, so you can test answers and follow-up questions locally.

Usage:  python chat_cli.py
"""

import llm
import rag

MAX_TURNS = 6


def main() -> None:
    print("Gym bot (local test). Ask a question. 'reset' clears history, Ctrl+C quits.\n")
    rag.warmup()
    history: list[dict] = []

    while True:
        try:
            q = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() == "reset":
            history.clear()
            print("(history cleared)\n")
            continue

        history.append({"role": "user", "content": q})
        chunks = rag.retrieve(q)
        answer = llm.get_answer(history, chunks)
        history.append({"role": "assistant", "content": answer})
        del history[:-MAX_TURNS]

        print(f"bot: {answer}")
        print(f"     (retrieved: {[c.splitlines()[0] for c in chunks]})\n")


if __name__ == "__main__":
    main()
