"""
OpenAI integration for this project: RAG (retrieval) + chat (generation).

RAG pipeline (beginner overview):
  1) Long text from the PDF → split_text_into_chunks (overlapping windows).
  2) Each chunk → embedding via OpenAI → vectors stored in FAISS (fast similarity search).
  3) User question → embedding → FAISS finds nearest chunk vectors → get_relevant_chunks
     builds one text block for the model.
  4) generate_answer sends that context + chat history + question to gpt-4o-mini.

PDF extraction stays in pdf_service.py; this file is chunk → embed → retrieve → answer.
"""

import os

import faiss
import numpy as np
from openai import OpenAI

# --- Models ---
# Same embedding model for chunks and questions so vectors live in the same space.
EMBEDDING_MODEL = "text-embedding-3-small"
# Final answer from the chat API.
CHAT_MODEL = "gpt-4o-mini"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


def get_openai_client() -> OpenAI:
    """
    Build an OpenAI client using OPENAI_API_KEY from the environment.

    If running inside Streamlit, also tries Streamlit secrets when env var is missing.
    Raises ValueError if no key is available (callers like Streamlit can show UI and stop).
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        try:
            from streamlit.errors import StreamlitSecretNotFoundError
            import streamlit as st

            try:
                api_key = st.secrets.get("OPENAI_API_KEY", None)
            except StreamlitSecretNotFoundError:
                api_key = None
        except ImportError:
            pass

    if not api_key:
        raise ValueError(
            "Missing OPENAI_API_KEY. Set it in your environment or Streamlit secrets."
        )

    return OpenAI(api_key=api_key)


# ---------------------------------------------------------------------------
# RAG — Step 1: chunking
# ---------------------------------------------------------------------------


def split_text_into_chunks(text: str, chunk_size: int = 1000, overlap: int = 250) -> list[str]:
    """
    Break long text into overlapping pieces (character-based, simple and robust).

    We slide a window of `chunk_size` and move by (chunk_size - overlap) each time.
    Overlap helps when a sentence is cut between two chunks.
    """
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


# ---------------------------------------------------------------------------
# RAG — Steps 2 & 3: embeddings + FAISS storage
# ---------------------------------------------------------------------------


def build_faiss_index(client: OpenAI, chunks: list[str]):
    """
    Embed every chunk with OpenAI, normalize vectors, store in a FAISS index.

    IndexFlatIP + unit vectors → inner product search ≈ cosine similarity.

    Returns:
        (faiss_index, chunks) or (None, None) if there is nothing to index.
    """
    if not chunks:
        return None, None

    # One API call: list of strings → list of embedding vectors.
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=chunks,
    )

    vectors = [item.embedding for item in response.data]
    vec_array = np.array(vectors, dtype="float32")

    # L2-normalize each row so dot product between rows = cosine similarity.
    norms = np.linalg.norm(vec_array, axis=1, keepdims=True) + 1e-10
    vec_array = vec_array / norms

    dim = vec_array.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vec_array)

    return index, chunks


def index_document_text(client: OpenAI, full_text: str):
    """
    Convenience after PDF extraction: chunk the full text and build the FAISS index.

    Returns the same tuple as build_faiss_index.
    """
    pieces = split_text_into_chunks(full_text)
    return build_faiss_index(client, pieces)


# ---------------------------------------------------------------------------
# RAG — Step 4: retrieve top relevant chunks as one context string
# ---------------------------------------------------------------------------


def get_relevant_chunks(
    client: OpenAI,
    question: str,
    index,
    chunks: list[str],
    k: int = 10,
    max_context_chars: int = 16000,
) -> str:
    """
    Embed the question (same model as chunks), search FAISS for k nearest neighbors,
    join chunk texts with separators, optionally truncate.
    """
    if index is None or not chunks:
        return ""

    # Light query expansion when the user says "wave" / "signal" (PDF may use other words).
    q_lower = question.lower()
    search_query = question
    if "wave" in q_lower or "signal" in q_lower:
        search_query = (
            question
            + " waveform signal generation simulated signals Hall sensor current sensor"
        )

    q_embedding = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[search_query],
    ).data[0].embedding

    q_vec = np.array([q_embedding], dtype="float32")
    q_norm = np.linalg.norm(q_vec, axis=1, keepdims=True) + 1e-10
    q_vec = q_vec / q_norm

    _, indices = index.search(q_vec, k)

    selected_chunks = [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]
    context = "\n\n----- CHUNK SEPARATOR -----\n\n".join(selected_chunks)

    if len(context) > max_context_chars:
        context = context[:max_context_chars]

    return context


# ---------------------------------------------------------------------------
# Chat — answer using retrieved context + memory
# ---------------------------------------------------------------------------


def generate_answer(
    context: str,
    question: str,
    chat_history: list[dict],
    *,
    client: OpenAI | None = None,
) -> str:
    """
    Call the chat API with system prompt, PDF chunk context, prior messages, and the new question.

    chat_history: [{"role": "user"|"assistant", "content": "..."}, ...] — do not include
    the current question yet; append after this call in the UI.

    Pass client=... when you already use the same client for embeddings (recommended).
    """
    if client is None:
        client = get_openai_client()

    system_prompt = (
        "You are a helpful assistant. Use the retrieved PDF chunks as evidence. "
        "If the PDF does not use the exact same words as the question, still answer using the "
        "closest relevant information from the chunks. "
        "If the question is about 'wave generation', interpret it as the generation of the "
        "PDF's simulated sensor signals / waveforms (e.g., Hall sensor signals and current sensor waveform). "
        "If the chunks truly have no relevant information, say you don't know."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"PDF CHUNKS (retrieved by similarity search):\n{context}",
        },
        *chat_history,
        {"role": "user", "content": question},
    ]

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
    )

    return resp.choices[0].message.content or ""
