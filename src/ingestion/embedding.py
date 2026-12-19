import os

from langchain_ollama import OllamaEmbeddings


def get_embedding_model():
    """Create and return the local embedding model."""
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text",
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434",
        ),
    )

    return embeddings
