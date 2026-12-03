# Spectra — AI Response Validation System with Hallucination Detection

> **Infosys Springboard Internship — Milestones 1, 2 & 3**  
> An intelligent multi-agent LLM-as-a-Judge platform for evaluating AI-generated responses across **Relevance**, **Accuracy**, **Hallucination Detection**, and **Completeness**, backed by RAG ground-truth retrieval, a weighted **Verdict Agent**, and **CSV Batch Evaluation**.

---

## Problem Statement

As AI-generated content becomes ubiquitous, there is a critical need to programmatically validate AI responses for factual accuracy, completeness, and hallucinations — confident but false claims fabricated by LLMs. Manual evaluation does not scale. **Spectra** automates this audit using specialized LLM-as-a-Judge agents grounded in a semantic ChromaDB reference knowledge base.

---

## Milestone Progress

| Milestone | Scope & Key Deliverables | Status |
|---|---|---|
| **Milestone 1** | Foundation, Architecture, Evaluation Input Module, RAG Knowledge Base (TruthfulQA + SQuAD), FastAPI Backend, SQLite Storage | ✅ Complete |
| **Milestone 2** | Relevance Judge (5-band rubric), Accuracy Judge (Correct vs. Incorrect claims), Hallucination Agent (sentence-level flagged claims), 12-Case Benchmark Validation Suite | ✅ Complete |
| **Milestone 3** | Completeness Judge (`ADDRESSED_ASPECTS` / `MISSING_ASPECTS`), Weighted Verdict Agent (`Pass` / `Needs Improvement` / `Fail`), Per-Dimension Results UI, CSV Batch Evaluation Module | ✅ Complete |

---

## Key Features

- **4 Specialized Judge Agents (Sequential Rate-Safe Execution):**
  - 🎯 **Relevance Judge (25%):** 5-band scoring rubric (`0–10`) catching off-topic responses and evasions with rubric-backed reasoning.
  - ✅ **Accuracy Judge (30%):** Compares claims against the Reference Answer or RAG chunks, separating `CORRECT_CLAIMS` and `INCORRECT_CLAIMS`.
  - 🚨 **Hallucination Detection Agent (30%):** Sentence-level claim decomposition flagging specific unsupported, contradicted, or fabricated statements (`CLAIM | STATUS | REASON`).
  - 📋 **Completeness Judge (15%):** Identifies sub-questions/requirements and outputs structured `ADDRESSED_ASPECTS` and `MISSING_ASPECTS`.
- **Verdict Agent (`backend/services/verdict_agent.py`):**
  - Combines dimension scores using a normalized weighted scoring model.
  - Classifies responses into **Pass** (`>= 7.0`), **Needs Improvement** (`4.0 – 6.99`), or **Fail** (`< 4.0`), with automatic **Fail** overrides for **severe hallucinations** or **critical factual inaccuracies** (`accuracy < 2.5`).
  - Generates `major_issues` and a `consolidated_reasoning` narrative.
- **CSV Batch Evaluation (`📦 Batch Evaluation`):**
  - Upload a CSV (`question`, `ai_response`, optional `reference_answer`, `source_document`).
  - Validates malformed/missing rows before execution and isolates per-row failures without aborting the batch.
  - Displays live progress, aggregated statistics (average scores, Pass / Needs Improvement / Fail counts, hallucination frequency %), structured results table, CSV export, and per-row inspector.
- **Dark Glassmorphic UI:** Custom dark-ambient Streamlit dashboard with glowing verdict cards, per-dimension reasoning & evidence expanders, and historical audit logs.

---

## Project Structure

```
ai-response-validator/
├── backend/
│   ├── main.py                         # FastAPI application entry point
│   ├── config.py                       # Pydantic-settings & dimension weights
│   ├── api/
│   │   └── routes.py                   # REST API endpoints (incl. /evaluate/batch)
│   ├── database/
│   │   └── db.py                       # SQLAlchemy async SQLite storage
│   ├── schemas/
│   │   └── models.py                   # Pydantic v2 models (Evaluation, Batch, Dimension)
│   └── services/
│       ├── embedding_service.py        # SentenceTransformers (all-MiniLM-L6-v2)
│       ├── vector_store_service.py     # ChromaDB persistent vector store
│       ├── kb_ingestion_service.py     # TruthfulQA + SQuAD loading & chunking
│       ├── rag_retrieval_service.py    # Semantic evidence retrieval
│       ├── gemini_service.py           # Gemini LLM-as-a-Judge & response parser
│       ├── verdict_agent.py            # Weighted Verdict Agent & reasoning synthesis (M3.2)
│       ├── batch_service.py            # CSV parsing, validation, & batch stats (M3.4)
│       └── evaluation_orchestrator.py  # Multi-agent evaluation pipeline
├── frontend/
│   ├── app.py                          # Streamlit multi-page app & glassmorphic theme
│   ├── config.py                       # Backend URL config
│   └── pages/
│       ├── dashboard.py                # Overview HUD & architecture workflow
│       ├── submit_evaluation.py        # Live evaluation form & per-dimension display (M3.3)
│       ├── batch_evaluation.py         # CSV batch upload, progress, & analytics (M3.4)
│       ├── view_results.py             # Historical audit logs & dimension breakdown
│       ├── knowledge_base.py           # KB indexing & semantic retrieval tester
│       └── settings.py                 # System & API configuration guide
├── data/
│   ├── benchmark_testset.json          # 12 curated Q&A benchmark cases (M2.4)
│   ├── chroma_db/                      # ChromaDB persistent storage (gitignored)
│   └── submissions/                    # SQLite database (gitignored)
├── tests/
│   ├── conftest.py
│   ├── test_kb_ingestion.py            # Chunking & text cleaning tests
│   ├── test_schemas.py                 # Pydantic schema validation tests
│   ├── test_orchestrator.py            # Pipeline & scoring tests (mocked LLM)
│   ├── test_milestone2_agents.py       # M2.1–M2.4 agent & benchmark tests
│   ├── test_milestone3.py              # M3.1–M3.4 completeness, verdict, & batch tests
│   └── test_api_endpoints.py           # FastAPI endpoint tests
├── run_agent_validation.py             # Automated 12-case benchmark validation runner
├── ARCHITECTURE.md                     # Full system architecture
├── requirements.txt
├── runtime.txt                         # Python 3.11.9 for deployment
├── start_backend.bat                   # Windows backend launcher
├── start_frontend.bat                  # Windows frontend launcher
└── README.md
```

---

## Technology Stack

| Component | Technology |
|---|---|
| **Frontend** | Streamlit (Dark Glassmorphic UI) + Pandas |
| **Backend** | FastAPI + Uvicorn |
| **Validation** | Pydantic v2 + `pydantic-settings` |
| **LLM Judge** | Google Gemini (`google-genai` SDK, `gemini-flash-lite-latest`) |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`, 384-dim) |
| **Vector DB** | ChromaDB (Cosine similarity) |
| **Submission DB** | SQLite + SQLAlchemy (async) |
| **Datasets** | TruthfulQA + SQuAD v1 (Hugging Face `datasets`) |
| **Testing** | Pytest |

---

## System Architecture

```
User Input / CSV Batch → FastAPI → Evaluation Orchestrator
                                          │
                  ┌───────────────────────┼───────────────────────┐
                  ▼                       ▼                       ▼
            RAG Retrieval         4 Judge Agents (Gemini)   Submission DB
            (ChromaDB)       Relevance → Accuracy → Hallucination  (SQLite)
                  │               → Completeness
                  └───────────────────────┘
                                          │
                                    Verdict Agent
                          (Weighted Score + Safety Overrides)
                                          │
                                 Streamlit Dashboard
```

---

## Evaluation Dimensions & Verdict Rules

| Dimension | Weight | Focus |
|---|---|---|
| **Relevance** | 25% | Direct alignment with the question (5-band rubric) |
| **Accuracy** | 30% | Factual correctness vs. reference answer / RAG chunks |
| **Hallucination** | 30% | Sentence-level grounding check (`10 = none`, `0 = severe`) |
| **Completeness** | 15% | Coverage of all sub-questions & identification of omissions |

**Final Verdict Mapping:**
- **Pass:** Weighted Score `>= 7.0` (and no critical overrides)
- **Needs Improvement:** Weighted Score `4.0 – 6.99`
- **Fail:** Weighted Score `< 4.0`, **OR** `hallucination_level == severe`, **OR** critical factual inaccuracy (`accuracy < 2.5`)

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/ralhanayushi/ai-response-validation-with-hallucination-detection.git
cd ai-response-validation-with-hallucination-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
Create a `.env` file from `.env.example` and add your Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-flash-lite-latest
```

### 4. Start the Application
**Option A — Windows Batch Scripts:**
Double-click `start_backend.bat`, then `start_frontend.bat`.

**Option B — Two Terminals:**
```bash
# Terminal 1 — Backend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend
python -m streamlit run frontend/app.py
```

### 5. Access
- **Frontend UI:** http://localhost:8501
- **Swagger API Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/api/v1/health

---

## Running Tests

Run the unit test suite (Gemini API calls are mocked so no API quota is consumed):
```bash
python -m pytest tests/test_milestone3.py tests/test_milestone2_agents.py tests/test_orchestrator.py tests/test_schemas.py tests/test_kb_ingestion.py -v
```
All **47 unit tests** pass.

To run the 12-case live benchmark validation against Gemini:
```bash
python run_agent_validation.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | System health & configuration check |
| `POST` | `/api/v1/evaluate/sync` | Submit and evaluate synchronously |
| `POST` | `/api/v1/evaluate` | Submit evaluation (background async) |
| `POST` | `/api/v1/evaluate/batch` | Upload CSV for automated batch evaluation (M3.4) |
| `POST` | `/api/v1/evaluate/upload` | Evaluate with uploaded PDF/TXT document |
| `GET` | `/api/v1/evaluate/{id}` | Retrieve evaluation result by ID |
| `GET` | `/api/v1/evaluations` | List past evaluations (paginated) |
| `GET` | `/api/v1/kb/stats` | Knowledge base chunk statistics |
| `POST` | `/api/v1/kb/build/sync` | Build KB from TruthfulQA + SQuAD |
| `POST` | `/api/v1/kb/retrieve` | Test semantic RAG retrieval |

---

## Security Notes
- API keys are read strictly from `.env` or Streamlit Secrets — never hardcoded or committed.
- Uploaded document contents are isolated inside prompt blocks as untrusted data.
- File upload size is capped at 10 MB.

---

*Developed for Infosys Springboard Internship — Ayushi Ralhan | Mentor: Devender Pratap*
