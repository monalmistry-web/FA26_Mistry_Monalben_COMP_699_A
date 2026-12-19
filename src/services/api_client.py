import os

import requests

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
)


def check_api_health():
    """Check whether the FastAPI backend is running."""
    response = requests.get(
        f"{API_BASE_URL}/health",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def upload_pdf(filename, content):
    """Upload a PDF to the FastAPI backend."""
    response = requests.post(
        f"{API_BASE_URL}/upload",
        files={
            "file": (filename, content, "application/pdf"),
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def process_pdf(source_id):
    """Process and index an uploaded PDF."""
    response = requests.post(
        f"{API_BASE_URL}/process",
        json={"source_id": source_id},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def ask_question(
    source_id,
    question,
    rag_mode,
    retrieval_method,
    answer_length,
):
    """Send a research question to the FastAPI backend."""
    response = requests.post(
        f"{API_BASE_URL}/ask",
        json={
            "source_id": source_id,
            "question": question,
            "rag_mode": rag_mode,
            "retrieval_method": retrieval_method,
            "answer_length": answer_length,
        },
        timeout=600,
    )
    response.raise_for_status()
    return response.json()
