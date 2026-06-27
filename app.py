import streamlit as st
from openai import OpenAI

from services.openai_service import generate_answer, get_openai_client
from services.pdf_service import extract_text_from_pdf
from services.rag_service import get_relevant_chunks, index_document_text


st.set_page_config(page_title="PDF Q&A (RAG)", page_icon="📄", layout="centered")
st.title("PDF Q&A with RAG (OpenAI)")
st.caption("Upload a PDF, we build a small search index from it, then answer questions using only the most relevant chunks.")

# --- Memory (chat history) ---
# We store the conversation in Streamlit session_state so it persists across reruns.
if "chat_history" not in st.session_state:
    # Each item is a dict like: {"role": "user"|"assistant", "content": "..."}
    st.session_state["chat_history"] = []


def get_client() -> OpenAI:
    """Same OpenAI client as embeddings/RAG; shows Streamlit error if key is missing."""
    try:
        return get_openai_client()
    except ValueError as e:
        st.error(str(e))
        st.stop()


uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_pdf is None:
    st.info("Upload a PDF to get started.")
    st.stop()

client = get_client()

with st.spinner("Reading PDF and building search index (RAG)..."):
    pdf_text = extract_text_from_pdf(uploaded_pdf)

    if not pdf_text:
        st.warning("Could not extract any text from this PDF (it might be scanned images).")
        st.stop()

    index, stored_chunks = index_document_text(client, pdf_text)

    st.session_state["faiss_index"] = index
    st.session_state["faiss_chunks"] = stored_chunks

st.success("PDF indexed. Ask a question below.")

# --- UI: show chat history clearly ---
# We display previous messages so the user can follow the conversation.
for msg in st.session_state["chat_history"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input box for the next user question.
question = st.chat_input("Type your question…")

if question:
    index = st.session_state.get("faiss_index")
    stored_chunks = st.session_state.get("faiss_chunks", [])

    with st.spinner("Searching PDF and thinking..."):
        # Retrieve a few more chunks to improve coverage (simple RAG quality boost).
        context = get_relevant_chunks(
            client,
            question,
            index,
            stored_chunks,
            k=10,
            max_context_chars=16000,
        )

        # OpenAI: system prompt + PDF context + prior chat + current question.
        answer = generate_answer(
            context,
            question,
            st.session_state["chat_history"],
            client=client,
        )
    # --- Memory: store the new turn in chat history ---
    st.session_state["chat_history"].append({"role": "user", "content": question})
    st.session_state["chat_history"].append({"role": "assistant", "content": answer})

    # Show the latest messages immediately (without waiting for another rerun).
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(answer)

    if not context:
        st.caption("No relevant chunks were found in the PDF for this question. Try a different query.")
