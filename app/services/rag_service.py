"""
rag_service.py

Implements the full RAG pipeline:
  Document Text
      ↓
  Chunking (sliding window)
      ↓
  Embeddings (sentence-transformers: all-MiniLM-L6-v2)
      ↓
  Vector Store (FAISS in-memory — swap for Qdrant/Chroma in production)
      ↓
  Semantic Search (top 20)
      ↓
  Reranking (cross-encoder: cross-encoder/ms-marco-MiniLM-L-6-v2)
      ↓
  Top-k Results
"""

import os
from typing import List, Dict, Any, Tuple

import numpy as np

# ── lazy imports so the app starts even if models are not downloaded yet ──
_embedder = None
_reranker = None
_faiss_index = None          # FAISS flat index
_chunk_store: List[Dict[str, Any]] = []   # [{document_id, title, chunk_text}]


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
        _embedder = SentenceTransformer(model_name)
    return _embedder


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        model_name = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        _reranker = CrossEncoder(model_name)
    return _reranker


def _get_faiss_index(dim: int):
    global _faiss_index
    if _faiss_index is None:
        import faiss
        _faiss_index = faiss.IndexFlatIP(dim)   # Inner-product (cosine after normalisation)
    return _faiss_index


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping word-level chunks.
    chunk_size=300 words, overlap=50 words.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


# ── Index ─────────────────────────────────────────────────────────────────────

def index_document(document_id: str, title: str, text: str) -> int:
    """
    Chunk document, generate embeddings, and add to the in-memory FAISS index.
    Returns the number of chunks indexed.
    """
    global _chunk_store

    # Remove any existing chunks for this document (re-index case)
    _chunk_store = [c for c in _chunk_store if c["document_id"] != document_id]

    chunks = chunk_text(text)
    if not chunks:
        return 0

    embedder = _get_embedder()
    embeddings = embedder.encode(chunks, normalize_embeddings=True).astype("float32")

    faiss_index = _get_faiss_index(embeddings.shape[1])
    faiss_index.add(embeddings)

    for chunk in chunks:
        _chunk_store.append({"document_id": document_id, "title": title, "chunk_text": chunk})

    return len(chunks)


def remove_document(document_id: str):
    """
    Remove all chunks for a document_id.
    Note: FAISS flat index doesn't support deletion; we rebuild the index.
    """
    global _chunk_store, _faiss_index

    remaining = [c for c in _chunk_store if c["document_id"] != document_id]
    if len(remaining) == len(_chunk_store):
        return False  # nothing removed

    _chunk_store = remaining
    _faiss_index = None  # reset

    if remaining:
        embedder = _get_embedder()
        texts = [c["chunk_text"] for c in remaining]
        embeddings = embedder.encode(texts, normalize_embeddings=True).astype("float32")
        _faiss_index = None  # let it be lazily re-created
        import faiss
        _faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
        _faiss_index.add(embeddings)

    return True


# ── Search + Rerank ───────────────────────────────────────────────────────────

def semantic_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Full RAG retrieval pipeline:
      1. Embed query
      2. Vector search → top 20 candidates
      3. Cross-encoder reranking → top_k results
    """
    if not _chunk_store or _faiss_index is None or _faiss_index.ntotal == 0:
        return []

    embedder = _get_embedder()
    query_vec = embedder.encode([query], normalize_embeddings=True).astype("float32")

    # Retrieve top-20 candidates
    retrieve_n = min(20, _faiss_index.ntotal)
    scores, indices = _faiss_index.search(query_vec, retrieve_n)

    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(_chunk_store):
            continue
        chunk = _chunk_store[idx]
        candidates.append({**chunk, "vector_score": float(score)})

    if not candidates:
        return []

    # Rerank with cross-encoder
    reranker = _get_reranker()
    pairs = [(query, c["chunk_text"]) for c in candidates]
    rerank_scores = reranker.predict(pairs)

    for c, s in zip(candidates, rerank_scores):
        c["rerank_score"] = float(s)

    # Sort by rerank score, return top_k
    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    top = candidates[:top_k]

    return [
        {
            "document_id": c["document_id"],
            "title": c["title"],
            "chunk_text": c["chunk_text"],
            "score": round(c["rerank_score"], 4),
        }
        for c in top
    ]


def get_document_context(document_id: str) -> List[str]:
    """Return all chunks for a specific document."""
    return [c["chunk_text"] for c in _chunk_store if c["document_id"] == document_id]
