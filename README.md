 & d:\practice\.venv\Scripts\Activate.ps1


# Make sure no venv is active (no (.venv) in prompt)
deactivate


uvicorn app.main:app --reload --port 8000





# In the uvicorn terminal:
cd d:\practice\rag-chatbot\backend
C:\Users\sowmya.mattaparthi\AppData\Local\Programs\Python\Python312\python.exe -m uvicorn app.main:app --reload --port 8000


# In the python terminal:
cd d:\practice\rag-chatbot\frontend
C:\Users\sowmya.mattaparthi\AppData\Local\Programs\Python\Python312\python.exe -m streamlit run app/main.py --server.port 8501


Remove-Item "d:\practice\rag-chatbot\backend\data\documents\EZFlow .pdf"
Remove-Item "d:\practice\rag-chatbot\backend\data\documents\level_1_-_The_Adventures_of_Tom_Sawyer_-_Penguin_Readers-min.pdf"


Remove-Item "d:\practice\rag-chatbot\backend\vector_store\documents.faiss"
Remove-Item "d:\practice\rag-chatbot\backend\vector_store\documents.pkl"


















# RAG Chatbot — Production Grade

> A production-ready Retrieval-Augmented Generation (RAG) chatbot that answers
> questions from your PDF documents using **FAISS** for vector search,
> **sentence-transformers** for free local embeddings, and **DeepSeek AI** as the LLM.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER BROWSER                                 │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ HTTP
┌──────────────────────────▼──────────────────────────────────────────┐
│              STREAMLIT FRONTEND  (Port 8501)                         │
│  ┌──────────┐  ┌────────────────┐  ┌──────────────────────────┐     │
│  │ Sidebar  │  │ Chat Interface │  │   Document Uploader      │     │
│  │ Status   │  │ + Sources      │  │   + Index Status         │     │
│  └──────────┘  └────────────────┘  └──────────────────────────┘     │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ REST API  (X-API-Key header)
┌──────────────────────────▼──────────────────────────────────────────┐
│              FASTAPI BACKEND  (Port 8000)                            │
│                                                                      │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  /api/v1/chat   /api/v1/documents/upload   /api/v1/health   │   │
│  └───────────────────────────┬──────────────────────────────────┘   │
│                              │                                       │
│  ┌───────────────────────────▼──────────────────────────────────┐   │
│  │                      RAG PIPELINE                             │   │
│  │                                                               │   │
│  │  User Question                                                │   │
│  │       │                                                       │   │
│  │       ▼                                                       │   │
│  │  ┌────────────┐  top-k chunks   ┌────────────────────────┐   │   │
│  │  │ Retriever  │ ──────────────► │     Generator          │   │   │
│  │  │  (FAISS)   │                 │  (DeepSeek via         │   │   │
│  │  └────────────┘                 │   LangChain prompt)    │   │   │
│  │                                 └────────────────────────┘   │   │
│  └───────────────────────────────────────────────────────────────┘   │
│                                                                      │
│  ┌───────────────────────────────────────────────────────────────┐   │
│  │                    SERVICES LAYER                              │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌─────────────────────┐ │   │
│  │  │  Document    │  │  Embedding   │  │   VectorStore       │ │   │
│  │  │  Service     │  │  Service     │  │   Service (FAISS)   │ │   │
│  │  │  (PyPDF +    │  │  (sentence-  │  │                     │ │   │
│  │  │   chunking)  │  │   transformers│  │                    │ │   │
│  │  └──────────────┘  └──────────────┘  └─────────────────────┘ │   │
│  └───────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────┘
          │                      │                     │
   ┌──────▼──────┐    ┌──────────▼─────┐    ┌─────────▼──────┐
   │  PDF Files  │    │   FAISS Index  │    │  DeepSeek API  │
   │  data/docs/ │    │  (disk cache)  │    │  (external)    │
   └─────────────┘    └────────────────┘    └────────────────┘
```

### How a Query is Processed

```
1. User types a question in Streamlit
2. Frontend calls POST /api/v1/chat with the question
3. Retriever embeds the question → queries FAISS top-k chunks
4. Generator formats: [System prompt] + [Numbered context chunks] + [Question]
5. DeepSeek LLM generates a grounded answer
6. Response returned with answer + source citations to the frontend
```

---

## Technologies

| Technology | Role | Why |
|---|---|---|
| **Python 3.11+** | Runtime | Latest stable, faster startup, improved typing |
| **FastAPI** | Backend REST API | Async-native, auto OpenAPI docs, Pydantic validation |
| **Streamlit** | Frontend UI | Production-ready data app UI with no frontend code |
| **LangChain** | RAG Orchestration | Unified document loaders, text splitters, prompt templates, LLM chains |
| **sentence-transformers** | Embeddings (**free**) | `all-MiniLM-L6-v2` runs locally, no API key, 384-dim vectors |
| **FAISS** | Vector Database | Facebook's production-grade ANN search, runs on CPU, persisted to disk |
| **DeepSeek API** | LLM | OpenAI-compatible API, cost-effective, strong reasoning |
| **PyPDF** | PDF Loading | Best PDF text extraction, preserves page metadata |
| **pydantic-settings** | Configuration | Type-safe env var loading with validation |
| **Loguru** | Structured Logging | Rotating files, coloured console, stdlib interception |
| **Docker + Compose** | Containerisation | Reproducible, portable, production-ready deployments |
| **uvicorn** | ASGI Server | Industry-standard async server for FastAPI |

---

## Project Structure

```
rag-chatbot/
├── .env.example                      ← Copy to .env, fill in secrets
├── .gitignore
├── docker-compose.yml                ← Orchestrate backend + frontend
├── Makefile                          ← Developer convenience commands
├── README.md
│
├── backend/                          ← FastAPI service
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── pyproject.toml                ← ruff + pytest config
│   │
│   ├── data/
│   │   └── documents/                ← *** PUT YOUR PDFs HERE ***
│   ├── vector_store/                 ← FAISS index (auto-created)
│   ├── logs/                         ← Rotating log files (auto-created)
│   │
│   ├── scripts/
│   │   └── ingest.py                 ← Standalone re-indexing script
│   │
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_health.py
│   │   └── test_rag_pipeline.py
│   │
│   └── app/
│       ├── config.py                 ← Settings (pydantic-settings)
│       ├── main.py                   ← FastAPI factory + lifespan
│       ├── exceptions.py             ← Typed exception hierarchy
│       ├── middleware.py             ← Request ID + timing middleware
│       │
│       ├── core/
│       │   ├── logger.py             ← Loguru setup + stdlib bridge
│       │   └── security.py           ← X-API-Key dependency
│       │
│       ├── models/
│       │   └── schemas.py            ← All Pydantic request/response models
│       │
│       ├── services/
│       │   ├── document_service.py   ← PDF loading + chunking
│       │   ├── embedding_service.py  ← sentence-transformers (cached singleton)
│       │   ├── vector_store_service.py ← FAISS CRUD
│       │   └── llm_service.py        ← DeepSeek LLM (cached singleton)
│       │
│       ├── rag/
│       │   ├── pipeline.py           ← Orchestrator: retrieve → generate
│       │   ├── retriever.py          ← FAISS similarity search + threshold
│       │   └── generator.py          ← Prompt construction + LLM call
│       │
│       └── api/
│           └── v1/
│               ├── router.py
│               └── endpoints/
│                   ├── chat.py       ← POST /chat
│                   ├── documents.py  ← POST /documents/upload, GET /status
│                   └── health.py     ← GET /health
│
└── frontend/                         ← Streamlit service
    ├── Dockerfile
    ├── requirements.txt
    └── app/
        ├── config.py                 ← Frontend settings (pydantic-settings)
        ├── main.py                   ← Streamlit entry point
        ├── api_client.py             ← HTTP client for backend API
        └── components/
            ├── chat_interface.py     ← Chat UI + source citations
            ├── sidebar.py            ← Status, settings, clear chat
            └── document_uploader.py  ← PDF upload UI + index stats
```

---

## Quick Start — Running Locally

### Prerequisites

- Python 3.11+
- A [DeepSeek API key](https://platform.deepseek.com)

### Step 1 — Clone and configure

```bash
# Navigate to the project
cd rag-chatbot

# Create your .env file from the template
cp .env.example .env
```

Open `.env` and set:

```env
DEEPSEEK_API_KEY=sk-your-deepseek-key-here
API_KEY=any-strong-random-string
```

### Step 2 — Install dependencies

```bash
# Backend
pip install -r backend/requirements.txt

# Frontend
pip install -r frontend/requirements.txt
```

### Step 3 — Add your PDFs

```
Copy your PDF documents into:    backend/data/documents/
```

Any number of PDFs is supported. Sub-directories are scanned recursively.

### Step 4 — Start the backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

On first start it will:
1. Download `all-MiniLM-L6-v2` from HuggingFace (~90 MB, once only)
2. Load and chunk all PDFs in `data/documents/`
3. Build and persist the FAISS index

### Step 5 — Start the frontend

Open a second terminal:

```bash
cd frontend
streamlit run app/main.py --server.port 8501
```

### Step 6 — Open the app

| Service | URL |
|---|---|
| **Streamlit UI** | http://localhost:8501 |
| **API Docs (Swagger)** | http://localhost:8000/api/docs |
| **API Docs (ReDoc)** | http://localhost:8000/api/redoc |

---

## Running with Docker (Recommended for Production)

### Prerequisites

- Docker Desktop
- Docker Compose

### Steps

```bash
# 1. Configure your .env
cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY and API_KEY

# 2. Add PDFs
#    Copy your files into backend/data/documents/

# 3. Build and start
docker compose up --build -d

# 4. Check logs
docker compose logs -f

# 5. Stop
docker compose down
```

Services start on the same ports as local development.

> **Note:** The first startup takes 2–3 minutes to download the embedding model.
> Use `docker compose logs -f backend` to monitor progress.

---

## Uploading Documents at Runtime

You don't need to restart the server to add new documents:

**Via Streamlit UI:**
1. Go to the **📄 Manage Documents** tab
2. Drag and drop PDF files
3. Click **Index Selected Files**

**Via API (curl):**
```bash
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -H "X-API-Key: your-api-key" \
  -F "file=@/path/to/document.pdf"
```

---

## Re-indexing from Scratch

If you want to rebuild the FAISS index after adding/removing documents:

```bash
cd backend
python scripts/ingest.py --force
```

---

## Running Tests

```bash
cd backend
pytest tests/ -v
```

---

## API Reference

All endpoints are documented interactively at `http://localhost:8000/api/docs`.

### POST `/api/v1/chat`

Ask a question. Requires `X-API-Key` header.

```json
Request:
{
  "question": "What is the refund policy?",
  "top_k": 5
}

Response:
{
  "answer": "According to the policy document, refunds are processed within 5-7 business days...",
  "sources": [
    {
      "content": "Refunds are processed within 5-7 business days after approval...",
      "source": "policy.pdf",
      "page": 3,
      "score": 0.28
    }
  ],
  "conversation_id": "abc-123",
  "processing_time_ms": 1842.5
}
```

### POST `/api/v1/documents/upload`

Upload and index a PDF. Requires `X-API-Key` header.

### GET `/api/v1/documents/status`

Get index statistics. Requires `X-API-Key` header.

### GET `/api/v1/health`

Check service health. No authentication required.

---

## Configuration Reference

All settings live in `.env`:

| Variable | Default | Description |
|---|---|---|
| `DEEPSEEK_API_KEY` | *(required)* | Your DeepSeek API key |
| `API_KEY` | *(required)* | Secret for X-API-Key header |
| `DEEPSEEK_MODEL` | `deepseek-chat` | DeepSeek model to use |
| `DEEPSEEK_TEMPERATURE` | `0.1` | Lower = more factual answers |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K_RETRIEVAL` | `5` | Chunks retrieved per question |
| `SIMILARITY_THRESHOLD` | `1.5` | FAISS L2 distance cutoff |
| `LOG_LEVEL` | `INFO` | DEBUG / INFO / WARNING / ERROR |

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `DEEPSEEK_API_KEY not set` | Add key to `.env` file |
| `Vector store is not ready` | Upload PDFs or check `data/documents/` folder |
| `Backend unreachable` in UI | Ensure `uvicorn` is running; check BACKEND_URL in `.env` |
| Slow first startup | Normal — embedding model downloads once (~90 MB) |
| Empty answers | Lower `SIMILARITY_THRESHOLD` or upload more relevant documents |
| `403 Forbidden` | Verify `API_KEY` in `.env` matches what frontend sends |
