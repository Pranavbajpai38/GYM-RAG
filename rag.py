"""Retrieval layer for the gym bot — genuine RAG.

Pipeline:
  1. Chunk `gym_knowledge.md` by markdown section (each section = one coherent topic).
  2. Embed each chunk with an on-device model (Chroma's default ONNX all-MiniLM-L6-v2 —
     no API key, no PyTorch, light enough for a free-tier deploy).
  3. Store the vectors in a persistent Chroma collection.
  4. At query time, embed the question and return the top-k most similar chunks.

Only those retrieved chunks are passed to the LLM for generation — so the bot grounds its
answers in semantically relevant context and scales as the knowledge base grows, instead of
stuffing the entire document into every prompt.
"""

import hashlib
import pathlib
import re

import chromadb
from chromadb.utils import embedding_functions

KB_PATH = pathlib.Path(__file__).with_name("gym_knowledge.md")
DB_DIR = pathlib.Path(__file__).with_name("chroma_db")
COLLECTION_NAME = "gym_kb"
TOP_K = 3

# On-device embedding model — swap here to use a different model (the rest of the code is
# agnostic to which embedder is used).
_embed_fn = embedding_functions.DefaultEmbeddingFunction()

_collection = None


def _chunk(markdown: str) -> list[str]:
    """Split the knowledge base into one chunk per level-2 (`## `) section.

    Section-based chunking keeps each vector focused on a single topic (fees, trainers,
    diet plans, …), which makes retrieval far more precise than fixed-size splitting.
    """
    # Split on level-2 headings; the part before the first `## ` (title + intro) is dropped.
    sections = re.split(r"(?m)^## ", markdown)
    chunks = []
    for section in sections[1:]:
        text = "## " + section.strip()
        if text.strip():
            chunks.append(text)
    return chunks


def _build_or_load():
    """Get the Chroma collection, syncing it with the current knowledge file.

    Chunk IDs are content hashes, so we only (re)embed chunks that actually changed and
    drop chunks that were removed — editing `gym_knowledge.md` stays cheap.
    """
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=_embed_fn
    )

    chunks = _chunk(KB_PATH.read_text())
    ids = [hashlib.sha1(c.encode()).hexdigest() for c in chunks]

    existing = set(collection.get()["ids"])
    desired = set(ids)

    new = [(i, c) for i, c in zip(ids, chunks) if i not in existing]
    if new:
        collection.add(ids=[i for i, _ in new], documents=[c for _, c in new])

    stale = list(existing - desired)
    if stale:
        collection.delete(ids=stale)

    return collection


def warmup() -> None:
    """Build/load the index eagerly (call at app startup so the first reply isn't slow)."""
    global _collection
    if _collection is None:
        _collection = _build_or_load()


def retrieve(query: str, k: int = TOP_K) -> list[str]:
    """Return the top-k knowledge chunks most relevant to `query`."""
    warmup()
    result = _collection.query(query_texts=[query], n_results=k)
    docs = result.get("documents") or [[]]
    return docs[0]


if __name__ == "__main__":
    # Inspect what retrieval returns: `python rag.py "do you have a non-veg diet plan?"`
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "do you have a non-veg diet plan?"
    print(f"Query: {q}\n")
    for i, chunk in enumerate(retrieve(q), 1):
        first_line = chunk.splitlines()[0]
        print(f"[{i}] {first_line}")
