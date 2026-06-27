# AI PDF Chatbot (RAG + Conversational Memory)

## Overview
This project is an AI-powered chatbot that can answer questions about the content of an uploaded PDF.

The core idea is **RAG (Retrieval-Augmented Generation)**:
1. Extract text from the PDF.
2. Split the text into chunks.
3. Embed the chunks with OpenAI.
4. Store embeddings in **FAISS** for similarity search.
5. Retrieve the most relevant chunks for each question and send them to **`gpt-4o-mini`** to generate grounded answers.

The Streamlit UI also includes **conversational memory** so follow-up questions can use the chat context.

## Features
- Upload a PDF and ask natural language questions
- RAG retrieval using FAISS + OpenAI embeddings
- Grounded responses using the retrieved PDF chunks
- Conversational chat history (Streamlit) for follow-up questions
- Separate **FastAPI backend** exposing `POST /ask` for production use

## Architecture (Step-by-Step Pipeline)
**A) Text Extraction**
- `services/pdf_service.py` reads the PDF with **PyPDF2**
- Pages are extracted page-by-page and labeled (e.g. `--- Page N ---`)

**B) Chunking**
- `services/openai_service.py` / `services/rag_service.py` splits extracted text into overlapping chunks

**C) Embeddings + Vector Store**
- Chunk embeddings are created with OpenAI (`text-embedding-3-small`)
- Embeddings are normalized and stored in a **FAISS** index for fast retrieval

**D) Retrieval**
- For a user question, the system creates an embedding
- FAISS retrieves the top relevant chunks
- Retrieved chunks are merged into a readable context string (with separators)

**E) Answer Generation**
- `services/openai_service.py` sends:
  - a system prompt
  - retrieved PDF chunks (context)
  - the chat memory (Streamlit version)
  - the current question
- The model answers using `gpt-4o-mini`

## Tech Stack
- Python 3.10
- Streamlit (UI)
- FastAPI + Uvicorn (backend API)
- PyPDF2 (PDF text extraction)
- OpenAI API (embeddings + chat completion)
- FAISS (vector similarity search)
- Docker (optional deployment)

## How to Run Locally

### 1) Set your OpenAI API key
Windows (PowerShell):
```powershell
$env:OPENAI_API_KEY="your_key_here"
```

### 2) Install dependencies
```powershell
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements.txt
```

## How to Run the Backend
Run the FastAPI server:
```powershell
.\venv\Scripts\python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

API docs:
- http://localhost:8000/docs

## API Endpoint
### `POST /ask`
**Accepts (multipart/form-data):**
- `pdf`: uploaded PDF file
- `question`: string question

**Returns (JSON):**
```json
{
  "answer": "..."
}
```

Example request:
```powershell
curl -X POST "http://localhost:8000/ask" `
  -F "pdf=@C:\path\to\file.pdf" `
  -F "question=Summarize the results section"
```

## Docker Instructions
### Build the Docker image
```powershell
docker build -t pdf-chatbot .
```

### Run the container
```powershell
docker run -p 8000:8000 -e OPENAI_API_KEY="your_key_here" pdf-chatbot
```

Backend:
- http://localhost:8000/docs

## Future Improvements
- Add OCR support for scanned PDFs (multimodal pipeline)
- Persist FAISS indexes per uploaded PDF (store on disk)
- Add “show sources” / citations (page numbers + chunk excerpts)
- Add hybrid retrieval (keyword + semantic search)
- Add streaming responses for a better UX

## Author
Hafiz Muhammad Ali
