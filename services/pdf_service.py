"""
PDF text extraction using PyPDF2.
Works with any file-like object PdfReader accepts (e.g. Streamlit upload, open(path,"rb"), BytesIO).
"""

from PyPDF2 import PdfReader


def extract_text_from_pdf(file) -> str:
    """
    Read a PDF and return all extractable text with page labels.

    Args:
        file: A path string, or a binary file-like object (e.g. uploaded file, BytesIO).

    Returns:
        Combined text from all pages, with --- Page N --- markers. Empty string if nothing found.
    """
    # PdfReader opens the PDF and exposes one reader.pages entry per page.
    reader = PdfReader(file)

    parts: list[str] = []

    # Walk pages in order; enumerate(..., start=1) gives human-friendly page numbers.
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            # Some PDFs break extraction on specific pages; skip bad pages instead of crashing.
            text = ""

        if text.strip():
            # Label so downstream chunking / RAG can see which page content came from.
            parts.append(f"\n\n--- Page {page_num} ---\n{text}")

    return "".join(parts).strip()
