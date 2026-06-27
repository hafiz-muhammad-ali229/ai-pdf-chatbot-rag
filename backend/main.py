import io
import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

# Project root on sys.path so `services.*` imports work (run from repo root or `python backend/main.py`).
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from services.openai_service import generate_answer, get_openai_client
from services.pdf_service import extract_text_from_pdf
from services.rag_service import get_relevant_chunks, index_document_text

app = FastAPI(title="PDF Chatbot Backend (RAG)")

# Same retrieval settings as the Streamlit app (single source of truth in openai_service defaults).
_RAG_K = 10
_RAG_MAX_CHARS = 16000


@app.post("/ask")
async def ask(
    pdf: UploadFile = File(...),
    question: str = Form(...),
):
    """
    Accept a PDF + a question, run RAG, return JSON: {"answer": "..."}.
    Stateless: no chat history (empty list passed to generate_answer).
    """
    try:
        client = get_openai_client()
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    pdf_bytes = await pdf.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

    # 1) PDF → text (PyPDF2 in pdf_service)
    pdf_text = extract_text_from_pdf(io.BytesIO(pdf_bytes))
    if not pdf_text:
        raise HTTPException(
            status_code=400,
            detail="Could not extract any text from the PDF.",
        )

    # 2) Chunk, embed, FAISS index (rag_service → openai_service)
    index, stored_chunks = index_document_text(client, pdf_text)

    # 3) Retrieve context for this question
    context = get_relevant_chunks(
        client,
        question,
        index,
        stored_chunks,
        k=_RAG_K,
        max_context_chars=_RAG_MAX_CHARS,
    )

    # 4) LLM answer (openai_service); no prior turns for this API
    answer = generate_answer(
        context,
        question,
        [],
        client=client,
    )
    return {"answer": answer}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
