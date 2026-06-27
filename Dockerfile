FROM python:3.10-slim

WORKDIR /app

# Copy the project files into the container.
COPY . .

# Install Python dependencies.
RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

# Run the FastAPI backend.
# We use a small root-level `main.py` wrapper that imports `backend.main:app`.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

