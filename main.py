"""
Docker entrypoint wrapper.

The real FastAPI app lives in `backend/main.py`.
This file exists so Docker can run `uvicorn main:app` as requested.
"""

from backend.main import app

