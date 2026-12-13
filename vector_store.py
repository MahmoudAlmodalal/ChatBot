"""ChromaDB-backed vector store with multilingual (Arabic + English) embeddings."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import chromadb
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
COLLECTION_NAME = "support_docs"
PERSIST_DIR = "chroma_db"

_client = chromadb.PersistentClient(path=PERSIST_DIR)
_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


@lru_cache(maxsize=1)
def _embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


def embed(texts: Iterable[str]) -> list[list[float]]:
    return _embedding_model().encode(list(texts), normalize_embeddings=True).tolist()


def add_documents(chunks: list[dict]) -> int:
    if not chunks:
        return 0
    ids = [c["id"] for c in chunks]
    docs = [c["text"] for c in chunks]
    metas = [{"url": c.get("url", ""), "title": c.get("title", "")} for c in chunks]
    embeddings = embed(docs)
    _collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    return len(chunks)


def query(text: str, k: int = 4) -> list[dict]:
    if k < 1:
        return []
    available = count()
    if not available:
        return []
    q_emb = embed([text])
    res = _collection.query(query_embeddings=q_emb, n_results=min(k, available))
    out: list[dict] = []
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    for doc, meta, dist in zip(docs, metas, dists):
        out.append(
            {
                "text": doc,
                "url": (meta or {}).get("url", ""),
                "title": (meta or {}).get("title", ""),
                "distance": dist,
            }
        )
    return out


def count() -> int:
    return _collection.count()
