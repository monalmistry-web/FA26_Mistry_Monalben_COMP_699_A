# Academic Research Paper Assistant

An AI-powered academic research assistant that allows students and researchers to upload academic PDF documents and ask questions using Retrieval-Augmented Generation (RAG).

The application generates answers based on uploaded research papers and provides page-level citations so users can verify the information in the original documents.

Built with Python, Streamlit, LangChain, FastAPI, ChromaDB, and Ollama, the application supports both Traditional RAG and Agentic RAG workflows. It also includes Docker-based deployment and LangSmith integration for monitoring LLM and agent execution.

## Project Features

### 1. Traditional RAG

- Upload and process academic PDF documents.
- Semantic similarity search for retrieving relevant document passages.
- Maximum Marginal Relevance (MMR) retrieval.
- Hybrid Search combining BM25 and vector search using Reciprocal Rank Fusion (RRF).
- Question decomposition for complex queries.
- Neighboring chunk expansion for additional context.
- Bibliography filtering and duplicate result removal.
- Page-level citations and citation validation.

### 2. Agentic RAG

- LangChain AI Agent implementation using `create_agent`.
- ReAct-style agent workflow.
- Tool and function calling.
- Automatic retrieval strategy selection.
- Retrieval tools for Similarity Search, MMR, and Hybrid Search.
- Traditional RAG and Agentic RAG modes in the Streamlit interface.
- Concise and Detailed answer options.
- Agent error handling and recovery.
- Agent execution performance monitoring.

### 3. FastAPI Backend

- REST API endpoints for health checks, PDF uploads, document processing, and question answering.
- Pydantic request and response validation.
- Interactive API documentation through Swagger UI.

### 4. Containerization and Monitoring

- Dockerfile and Docker Compose configuration.
- Separate API and Streamlit application services.
- LangSmith integration for LLM tracing and agent execution monitoring.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| Backend | FastAPI, REST APIs |
| AI Framework | LangChain |
| AI Agent | LangChain `create_agent` |
| Language Model | Qwen3:8b |
| Embedding Model | nomic-embed-text |
| Vector Database | ChromaDB |
| Retrieval Methods | Similarity Search, MMR, BM25, Hybrid Search, RRF |
| PDF Processing | pypdf |
| Data Validation | Pydantic |
| Monitoring | LangSmith |
| Containerization | Docker, Docker Compose |
| Testing | pytest |
| Code Quality | Ruff |
| Dependency Management | uv |
| Local Model Runtime | Ollama |

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B --> C[FastAPI Backend]
    C --> D[RAG Service]

    D --> E{RAG Mode}

    E --> F[Traditional RAG]
    E --> G[Agentic RAG]

    F --> H[Retrieval Pipeline]
    G --> I[LangChain AI Agent]
    I --> J[Retrieval Tool Selection]
    J --> H

    H --> K[Similarity Search]
    H --> L[MMR Search]
    H --> M[Hybrid Search]

    K --> N[ChromaDB Vector Store]
    L --> N

    M --> O[Vector Retrieval]
    M --> P[BM25 Retrieval]

    O --> Q[Reciprocal Rank Fusion]
    P --> Q

    N --> R[Retrieved Context]
    Q --> R

    R --> S[Qwen3:8b]
    S --> T[Answer Generation]
    T --> U[Citation Validation]
    U --> V[Answer with Page Citations]

    I -.-> W[LangSmith Tracing]
    S -.-> W
```

## Evaluation and Testing

### Traditional RAG Evaluation

The Traditional RAG evaluation was conducted using a dataset of 12 questions across four academic research papers.

| Evaluation Metric | Result |
|---|---:|
| Evaluation Questions | 12 |
| Citation Validation | 12/12 (100%) |
| Invalid Page Citations | 0 |
| Expected-Page Retrieval Coverage | 92% |
| Evaluation Errors | 0 |

The evaluation dataset, evaluation script, and recorded results are available in the `evaluation/` directory.

**Note:** These benchmark results represent the Traditional RAG evaluation. Agentic RAG was tested separately through manual UI testing and API integration testing.

### Automated Testing and Code Quality

- 22 pytest tests passed.
- Ruff code-quality checks passed.
- API integration testing completed for health checks, PDF uploads, document processing, and question answering.
- Traditional RAG retrieval methods tested through the API and Streamlit interface.
- Agentic RAG tested with automatic retrieval selection and individual retrieval strategies.
- Citation validation checked during answer generation.

## Getting Started

### Prerequisites

- Python 3.13
- Docker Desktop
- Ollama
- Git

### 1. Install Ollama Models

Install Ollama and download the required models:

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

Ensure Ollama is running and accessible to the application.

### 2. Clone the Repository

```bash
git clone https://github.com/monalmistry-web/FA26_Mistry_Monalben_COMP_699_A.git

cd FA26_Mistry_Monalben_COMP_699_A
```

### 3. Configure Environment Variables

Create a `.env` file in the project root if you want to enable LangSmith tracing.

Add your own LangSmith credentials:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=academic-research-paper-assistant
```

Never commit your actual `.env` file or API key to GitHub.

### 4. Build and Run with Docker Compose

```bash
docker compose up --build
```

### 5. Access the Application

| Service | URL |
|---|---|
| Streamlit Application | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |

To stop the application:

```bash
docker compose down
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/upload` | Upload an academic PDF |
| POST | `/process` | Process and index an uploaded document |
| POST | `/ask` | Ask a question about uploaded documents |

## Project Structure

```text
FA26_Mistry_Monalben_COMP_699_A/
│
├── data/
│   ├── papers/                 # Local academic PDF documents
│   ├── uploads/                # Uploaded PDF files
│   └── chroma/                 # Local ChromaDB storage
│
├── docs/
│   ├── Step_1/                 # Software requirements and architecture
│   ├── Step_2/                 # Implementation documentation
│   ├── Step_3/                 # Project progress report
│   └── README.md
│
├── evaluation/
│   ├── evaluation_dataset.json
│   ├── evaluation_results.json
│   ├── evaluation_results_RAG_Q1.json
│   ├── evaluation_results_RAG_Q3.json
│   └── run_evaluation.py
│
├── src/
│   ├── agent/
│   │   ├── research_agent.py
│   │   └── retrieval_tools.py
│   │
│   ├── api/
│   │   └── main.py
│   │
│   ├── generation/
│   │   └── answer_generator.py
│   │
│   ├── ingestion/
│   │   ├── embedding.py
│   │   ├── pdf_loader.py
│   │   └── text_splitter.py
│   │
│   ├── retrieval/
│   │   └── vector_store.py
│   │
│   ├── services/
│   │   ├── api_client.py
│   │   └── rag_service.py
│   │
│   ├── app.py
│   └── styles.css
│
├── tests/
│   ├── test_answer_citations.py
│   ├── test_answer_generator.py
│   ├── test_embedding.py
│   ├── test_neighbor_expansion.py
│   ├── test_pdf_loader.py
│   ├── test_rag_integration.py
│   ├── test_text_splitter.py
│   └── test_vector_store.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

*Note: The `data/` directories contain local documents and database files and are not included as sample PDFs in the public repository.*

## Scope and Limitations

- Designed for academic PDFs containing selectable text.
- Scanned PDFs and OCR processing are not currently supported.
- Uses locally running Ollama models for embeddings and answer generation.
- Answers are generated using retrieved document context.
- Page-level citations help users verify supporting information.

## Future Improvements

- Support for scanned PDFs and OCR.
- Additional retrieval and reranking strategies.
- Expanded evaluation of Agentic RAG workflows.
- Further improvements to answer accuracy and retrieval performance.

## Author

**Monalben Mistry**

- GitHub: https://github.com/monalmistry-web
- LinkedIn: https://www.linkedin.com/in/monalmistry/

## Application Screenshots

### 1. Main Application
![Main Application](docs/screenshots/main-application.png)

### 2. Traditional RAG Configuration
![Traditional RAG Configuration](docs/screenshots/traditional-rag-configuration.png)

### 3. Traditional RAG Generated Answer
![Traditional RAG Answer](docs/screenshots/traditional-rag-answer.png)

### 4. Agentic RAG Configuration
![Agentic RAG Configuration](docs/screenshots/agentic-rag-configuration.png)

### 5. Agentic RAG Generated Answer
![Agentic RAG Answer](docs/screenshots/agentic-rag-answer.png)

### 6. FastAPI Swagger UI
![FastAPI Swagger UI](docs/screenshots/fastapi-swagger-ui.png)