import hashlib
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from ingestion.pdf_loader import extract_pages_from_pdf
from ingestion.text_splitter import split_pages_into_chunks
from retrieval.vector_store import (
    add_chunks_to_vector_store,
    create_vector_store,
)
from services.rag_service import ask_question

app = FastAPI(
    title="Academic Research Paper Assistant API",
    description="REST API for Traditional and Agentic RAG.",
    version="1.0.0",
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class HealthResponse(BaseModel):
    status: str


class UploadResponse(BaseModel):
    filename: str
    source_id: str
    size_bytes: int
    page_count: int
    chunk_count: int
    extracted_text: str
    message: str


class ProcessResponse(BaseModel):
    source_id: str
    page_count: int
    chunk_count: int
    extracted_text: str
    message: str


class SupportingEvidence(BaseModel):
    page: int
    text: str


class AskResponse(BaseModel):
    source_id: str
    question: str
    rag_mode: str
    retrieval_method: str
    answer_length: str
    answer: str
    selected_tools: list[str]
    citation_validation: dict
    retrieval_time: float
    generation_time: float
    total_time: float
    retrieved_passage_count: int
    supporting_evidence: list[SupportingEvidence]


class ProcessRequest(BaseModel):
    source_id: str


class AskRequest(BaseModel):
    source_id: str
    question: str
    rag_mode: Literal["Traditional RAG", "Agentic RAG"] = "Traditional RAG"
    retrieval_method: Literal["Similarity Search", "MMR", "Hybrid Search"] = (
        "Similarity Search"
    )
    answer_length: Literal["Concise", "Detailed"] = "Concise"


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check whether the API server is running."""
    return {"status": "healthy"}


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: Annotated[UploadFile, File()]):
    """Upload a PDF and return its document preview."""

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    content = await file.read()

    if not content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF is empty.",
        )

    source_id = hashlib.sha256(content).hexdigest()
    file_path = UPLOAD_DIR / f"{source_id}.pdf"

    try:
        await file.seek(0)

        page_count, pages = extract_pages_from_pdf(file.file)

        full_text = "\n\n".join(page["text"] for page in pages)

        chunks = []

        if full_text.strip():
            chunks = split_pages_into_chunks(pages)

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to open PDF: {error}",
        ) from error

    file_path.write_bytes(content)

    return {
        "filename": file.filename,
        "source_id": source_id,
        "size_bytes": len(content),
        "page_count": page_count,
        "chunk_count": len(chunks),
        "extracted_text": full_text,
        "message": "PDF uploaded successfully.",
    }


@app.post("/process", response_model=ProcessResponse)
def process_pdf(request: ProcessRequest):
    """Process an uploaded PDF and store its embeddings."""

    source_id = request.source_id

    if len(source_id) != 64 or any(
        char not in "0123456789abcdef" for char in source_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid source ID.",
        )

    file_path = UPLOAD_DIR / f"{source_id}.pdf"

    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded PDF not found.",
        )

    try:
        with file_path.open("rb") as pdf_file:
            page_count, pages = extract_pages_from_pdf(pdf_file)

        full_text = "\n\n".join(page["text"] for page in pages)

        if not full_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No selectable text was found.",
            )

        chunks = split_pages_into_chunks(pages)

        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No text chunks were available.",
            )

        vector_store = create_vector_store()

        add_chunks_to_vector_store(
            vector_store,
            chunks,
            source_id,
        )

        return {
            "source_id": source_id,
            "page_count": page_count,
            "chunk_count": len(chunks),
            "extracted_text": full_text,
            "message": "Research paper processed successfully.",
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to process the research paper.",
        ) from error


@app.post("/ask", response_model=AskResponse)
def ask_research_question(request: AskRequest):
    """Generate an answer using Traditional or Agentic RAG."""

    source_id = request.source_id

    if len(source_id) != 64 or any(
        char not in "0123456789abcdef" for char in source_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid source ID.",
        )

    try:
        return ask_question(
            source_id=source_id,
            question=request.question,
            rag_mode=request.rag_mode,
            retrieval_method=request.retrieval_method,
            answer_length=request.answer_length,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to generate an answer.",
        ) from error
