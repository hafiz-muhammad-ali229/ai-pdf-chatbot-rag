"""
RAG: chunking, embeddings, FAISS, retrieval.

Implementation lives in ``openai_service``; this module re-exports the same API
so the app can import RAG helpers from ``services.rag_service``.
"""

from services.openai_service import (
    EMBEDDING_MODEL,
    build_faiss_index,
    get_relevant_chunks,
    index_document_text,
    split_text_into_chunks,
)

__all__ = [
    "EMBEDDING_MODEL",
    "build_faiss_index",
    "get_relevant_chunks",
    "index_document_text",
    "split_text_into_chunks",
]
