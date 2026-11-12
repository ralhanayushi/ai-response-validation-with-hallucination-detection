# AI Response Validation System with Hallucination Detection

> **Infosys Springboard Internship — Milestone 1**
> An intelligent multi-agent platform for evaluating AI-generated responses across
> relevance, accuracy, hallucination, and completeness dimensions using RAG-grounded evaluation.

---

## Problem Statement

As AI-generated content becomes ubiquitous, there is a critical need to programmatically validate
AI responses for factual accuracy and detect hallucinations — confident but false claims fabricated
by LLMs. Manual evaluation does not scale. This system automates the evaluation process using an
LLM-as-a-Judge architecture grounded in a semantic reference knowledge base.

---

## Features (Milestone 1)

| Feature | Status |
|---------|--------|
| ✅ Evaluation Input Module (M1.3) | Implemented |
| ✅ Reference Knowledge Base with TruthfulQA + SQuAD (M1.4) | Implemented |
| ✅ System Architecture Design (M1.2) | Documented |
| ✅ Research & Technical Understanding (M1.1) | Documented |
| ✅ FastAPI REST Backend with 10 endpoints | Implemented |
| ✅ Streamlit 5-page Dashboard | Implemented |
| ✅ 4-Agent Evaluation Pipeline (Relevance, Accuracy, Hallucination, Completeness) | Implemented |
| ✅ RAG Retrieval with ChromaDB + SentenceTransformers | Implemented |
| ✅ SQLite persistent submission storage | Implemented |
| ✅ Pytest test suite (20+ tests) | Implemented |

---

## Project Structure

```
ai-response-validator/
├── backend/
│   ├── main.py                      # FastAPI application entry point
│   ├── config.py                    # Pydantic-settings configuration
│   ├── api/
│   │   └── routes.py                # All 10+ REST endpoints
│   ├── database/
│   │   └── db.py                    # SQLAlchemy async DB + EvaluationRecord model
│   ├── schemas/
│   │   └── models.py                # Pydantic v2 data models
│   └── services/
│       ├── embedding_service.py     # SentenceTransformers wrapper
│       ├── vector_store_service.py  # ChromaDB wrapper
│       ├── kb_ingestion_service.py  # TruthfulQA + SQuAD loading & indexing
│       ├── rag_retrieval_service.py # Semantic evidence retrieval
│       ├── gemini_service.py        # Gemini LLM-as-a-Judge calls
│       └── evaluation_orchestrator.py  # Multi-agent evaluation pipeline
├── frontend/
│   ├── app.py                       # Streamlit multi-page app
│   └── pages/
│       ├── dashboard.py             # Home dashboard
│       ├── submit_evaluation.py     # Evaluation input form (M1.3)
│       ├── knowledge_base.py        # KB management & retrieval test
│       ├── view_results.py          # Past evaluation results
│       └── settings.py             # Configuration guide
├── tests/
│   ├── conftest.py                  # Shared fixtures
│   ├── test_kb_ingestion.py         # Chunking & cleaning tests
│   ├── test_schemas.py              # Input validation tests
│   ├── test_orchestrator.py         # Agent pipeline tests (mocked LLM)
│   └── test_api_endpoints.py        # FastAPI endpoint tests
├── data/
│   ├── chroma_db/                   # ChromaDB persistent storage
│   └── submissions/                 # SQLite database
├── docs/
├── ARCHITECTURE.md                  # Full system architecture
├── requirements.txt
├── .env.example
├── .gitignore
├── run.py
└── README.md
```

---

## Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Frontend | Streamlit | 1.40 |
| Backend | FastAPI + Uvicorn | 0.115 / 0.32 |
| Validation | Pydantic v2 + pydantic-settings | 2.10 |
| LLM | Google Gemini (gemini-2.0-flash) | google-genai 1.0 |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) | 3.3 |
| Vector DB | ChromaDB (HNSW, cosine) | 0.5 |
| Submission DB | SQLite + SQLAlchemy (async) | 2.0 |
| Datasets | TruthfulQA + SQuAD (Hugging Face) | datasets 3.1 |
| PDF Parsing | PyMuPDF | 1.24 |
| Testing | pytest + pytest-asyncio | 8.3 |

---

## System Architecture

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full architecture diagram, agent responsibilities,
scoring dimensions, data flow, and knowledge base design.

### Quick Summary

```
User Input → FastAPI → Evaluation Orchestrator
                              │
                 ┌────────────┼────────────┐
                 ▼            ▼            ▼
           RAG Retrieval  Gemini LLM   Submission DB
           (ChromaDB)    Judge Agents  (SQLite)
                 │            │
                 └────────────┘
                              │
                     Verdict + Scores → Dashboard
```

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/ai-response-validator.git
cd ai-response-validator
```

### 2. Create Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 5. Start the Backend
```bash
python -m uvicorn backend.main:app --reload --port 8000
```

### 6. Start the Frontend (new terminal)
```bash
python -m streamlit run frontend/app.py
```

### 7. Build the Knowledge Base
```bash
# Via API (browser):
# POST http://localhost:8000/api/v1/kb/build/sync

# Or via curl:
curl -X POST "http://localhost:8000/api/v1/kb/build/sync"
```

### 8. Access
- **Frontend:** http://localhost:8501
- **API Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/api/v1/health

---

## Running Tests

```bash
python -m pytest tests/ -v
```

Expected output: **15+ tests passing** (Gemini API calls are mocked; no paid API usage in tests).

---

## RAG Workflow

```
1. User submits: Question + AI Response + [Reference Answer] + [Source Document]
2. Question is embedded → ChromaDB semantic search → Top-5 evidence chunks retrieved
3. Second retrieval pass: Question + Response combined → deduplicated merge
4. 4 LLM-as-a-Judge agents called in parallel with structured prompts:
   - Relevance Judge (25% weight)
   - Accuracy Judge (30% weight)
   - Hallucination Detection Agent (30% weight)
   - Completeness Judge (15% weight)
5. Weighted average → Verdict (PASS / PARTIAL / FAIL)
6. Result stored in SQLite + returned to frontend
```

---

## Evaluation Dimensions

| Dimension | Weight | Meaning |
|-----------|--------|---------|
| Relevance | 25% | Does the response answer the question? |
| Accuracy | 30% | Are the facts correct per evidence? |
| Hallucination | 30% | Are there fabricated claims? (10 = none) |
| Completeness | 15% | Is the response thorough? |

**Verdict:** PASS ≥7.0 | PARTIAL 4–7 | FAIL <4.0 (or severe hallucination)

---

## Knowledge Base

The reference KB is seeded from:

1. **[TruthfulQA](https://huggingface.co/datasets/truthful_qa)** — 817 questions testing AI truthfulness across 38 categories. Ground truth answers provided.
2. **[SQuAD v1](https://huggingface.co/datasets/rajpurkar/squad)** — 100K+ QA pairs from Wikipedia. Paragraphs provide context grounding.

Both are loaded from Hugging Face, cleaned, chunked (400 char chunks with 80-char overlap), embedded with `all-MiniLM-L6-v2`, and indexed into ChromaDB with full provenance metadata.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/health` | System health check |
| POST | `/api/v1/evaluate/sync` | Submit + evaluate synchronously |
| POST | `/api/v1/evaluate` | Submit (async background processing) |
| GET | `/api/v1/evaluate/{id}` | Get evaluation result by ID |
| GET | `/api/v1/evaluations` | List all evaluations (paginated) |
| GET | `/api/v1/kb/stats` | Knowledge base statistics |
| POST | `/api/v1/kb/build/sync` | Build KB from datasets (sync) |
| POST | `/api/v1/kb/build` | Build KB (background) |
| POST | `/api/v1/kb/retrieve` | Test semantic retrieval |
| POST | `/api/v1/evaluate/upload` | Evaluate with uploaded document |

---

## Security Notes

- API keys are never hardcoded — always read from `.env`
- Document contents are treated as untrusted data in LLM prompts (prompt sandbox)
- API keys are never returned in API responses
- File upload size is capped at 10 MB

---

## Upcoming Milestones

| Milestone | Focus |
|-----------|-------|
| M2 | Full evaluation agent implementation with RAGAS-inspired scoring |
| M3 | Batch evaluation, report generation, dashboard analytics |
| M4 | Feedback loop, model comparison, production hardening |

---

## License

MIT License — Free to use for academic and educational purposes.

---

*Developed for Infosys Springboard Internship — Mentor: Devender Pratap*
