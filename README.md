# Spectra — AI Response Validation System with Hallucination Detection

> **Milestones 1, 2 & 3**  
> An automated multi-agent LLM-as-a-Judge platform that evaluates AI-generated responses across **Relevance**, **Accuracy**, **Hallucination Detection**, and **Completeness**, backed by RAG ground-truth retrieval, a weighted **Verdict Agent**, per-dimension audit visualizations, and **CSV Batch Evaluation**.

---

## Problem Statement

As AI-generated content becomes ubiquitous, there is a critical need to programmatically validate AI responses for factual accuracy, completeness, and hallucinations — confident but false claims fabricated by LLMs. Manual evaluation does not scale. **Spectra** automates this workflow using specialized LLM-as-a-Judge agents grounded in a semantic ChromaDB reference knowledge base.

---

## Milestone Breakdown & Implementation Mapping

### Milestone 1 — Foundation, Architecture & Knowledge Base
| Sub-Milestone | Scope & Implementation | Key Files |
|---|---|---|
| **M1.1 — Research & Technical Understanding** | Studied LLM-as-a-Judge evaluation, factuality/faithfulness/relevance/completeness dimensions, RAGAS/TruLens concepts, and TruthfulQA + SQuAD benchmarks. | `ARCHITECTURE.md`, `README.md` |
| **M1.2 — System Architecture** | Designed end-to-end data flow, agent responsibilities (Orchestrator, 4 Judge Agents, Verdict Agent), scoring weights, and Pydantic schemas. | `ARCHITECTURE.md`, `backend/schemas/models.py` |
| **M1.3 — Evaluation Input Module** | Built single submission interface accepting `question`, `ai_response`, optional `reference_answer`, and optional `source_document` (or PDF/TXT upload) with Pydantic validation & SQLite persistence. | `frontend/pages/submit_evaluation.py`, `backend/api/routes.py`, `backend/database/db.py` |
| **M1.4 — Reference Knowledge Base** | Seeded ChromaDB with cleaned & chunked (400 chars, 80 overlap) TruthfulQA and SQuAD v1 passages embedded via `all-MiniLM-L6-v2` (384-dim) for semantic RAG retrieval. | `backend/services/kb_ingestion_service.py`, `backend/services/rag_retrieval_service.py`, `frontend/pages/knowledge_base.py` |

### Milestone 2 — Evaluation Judge Agents & Consistency Validation
| Sub-Milestone | Scope & Implementation | Key Files |
|---|---|---|
| **M2.1 — Relevance Judge Agent** | Evaluates direct question-response alignment using a 5-band scoring rubric (`0–10`) with detailed explanation, handling fully relevant, partially relevant, and off-topic evasions. | `backend/services/gemini_service.py` (`evaluate_relevance`) |
| **M2.2 — Accuracy Judge Agent** | Compares AI claims against `reference_answer` or RAG-retrieved chunks, separating verified `CORRECT_CLAIMS` vs. `INCORRECT_CLAIMS` with supporting evidence. | `backend/services/gemini_service.py` (`evaluate_accuracy`) |
| **M2.3 — Hallucination Detection Agent** | Breaks responses into individual factual statements, cross-references against RAG ground truth, and flags specific unsupported/contradicted/fabricated claims (`CLAIM \| STATUS \| REASON`) with severity (`none` / `minor` / `moderate` / `severe`). | `backend/services/gemini_service.py` (`evaluate_hallucination`) |
| **M2.4 — Agent Evaluation & Consistency Validation** | Created a 12-case curated benchmark dataset (`data/benchmark_testset.json`) across 6 response categories from TruthfulQA & SQuAD, an automated validation runner, and unit tests checking scoring consistency and severe-hallucination overrides. | `data/benchmark_testset.json`, `run_agent_validation.py`, `tests/test_milestone2_agents.py` |

### Milestone 3 — Completeness, Verdict, Results Display & Batch Evaluation
| Sub-Milestone | Scope & Implementation | Key Files |
|---|---|---|
| **M3.1 — Completeness Judge Agent** | Identifies sub-questions and expected points from the question + reference/RAG context, scores completeness on a 5-band rubric (`0–10`), and returns structured `ADDRESSED_ASPECTS`, `MISSING_ASPECTS`, and reasoning. | `backend/services/gemini_service.py` (`evaluate_completeness`), `backend/schemas/models.py` |
| **M3.2 — Verdict Agent & Weighted Evaluation** | Aggregates all 4 dimensions via weighted average (Relevance 25%, Accuracy 30%, Hallucination 30%, Completeness 15%), applies critical overrides (severe hallucination or accuracy `< 2.5` → `Fail`), classifies into **Pass** / **Needs Improvement** / **Fail**, and synthesizes `major_issues` + `consolidated_reasoning`. | `backend/services/verdict_agent.py`, `backend/services/evaluation_orchestrator.py` |
| **M3.3 — Per-Dimension Scoring & Results Display** | Dark glassmorphic UI displaying overall verdict card, composite score, consolidated reasoning, major issues, 4 individual dimension cards with progress bars, reasoning & evidence expanders, flagged hallucination cards, completeness coverage/omissions, and historical audit logs. | `frontend/pages/submit_evaluation.py`, `frontend/pages/view_results.py`, `frontend/app.py` |
| **M3.4 — Batch Evaluation Module** | CSV upload (`question`, `ai_response`, optional `reference_answer`, `source_document`), pre-run row validation, error-isolated execution through the orchestrator, live progress bar, aggregated stats (avg scores, Pass/Needs Improvement/Fail counts, hallucination frequency %), results table, CSV export, and per-record inspector. | `backend/services/batch_service.py`, `backend/api/routes.py` (`/evaluate/batch`), `frontend/pages/batch_evaluation.py`, `tests/test_milestone3.py` |

### Milestone 4 — Scoring Dashboard, PDF Export, E2E Testing & Final Report
| Sub-Milestone | Scope & Implementation | Key Files |
|---|---|---|
| **M4.1 — Evaluation Scoring Dashboard** | Interactive Plotly analytics dashboard visualizing Pass/Needs Improvement/Fail rates, average dimension scores, hallucination severity frequency, and quality trends across batch runs and SQLite history. | `frontend/pages/scoring_dashboard.py`, `frontend/app.py` |
| **M4.2 — Structured PDF Report Export** | ReportLab-powered PDF summary report generator with Executive Summary, Dimension Breakdown, Flagged Responses & Hallucination Audit, and data-driven Improvement Recommendations. | `backend/services/pdf_report_service.py`, `backend/api/routes.py` (`/evaluate/batch/report/pdf`) |
| **M4.3 — End-to-End & Consistency Testing** | End-to-end verification across single, batch, PDF export, and history endpoints (`51 passed` unit/integration tests + `25/25` live benchmark verdict accuracy). | `tests/test_milestone4.py`, `docs/MILESTONE_2_VALIDATION_REPORT.md` |
| **M4.4 — Final Report & Two-System Demo** | Comparative evaluation of two distinct AI systems (Grounded RAG Assistant vs. Unverified Baseline Model) with exported PDFs and final project report. | `run_two_system_comparison.py`, `docs/TWO_SYSTEM_EVALUATION.md`, `docs/FINAL_PROJECT_REPORT.md` |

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

See [ARCHITECTURE.md](./ARCHITECTURE.md) for detailed component diagrams and data flow.

---

## Evaluation Dimensions & Verdict Rules

| Dimension | Weight | Focus |
|---|---|---|
| **Relevance** | 25% | Direct alignment with the prompt on a 5-band rubric (`0–10`) |
| **Accuracy** | 30% | Factual correctness & claim breakdown vs. reference / RAG chunks |
| **Hallucination** | 30% | Sentence-level grounding check (`10 = none`, `0 = severe`) |
| **Completeness** | 15% | Sub-question coverage & identification of `MISSING_ASPECTS` |

**Final Verdict Thresholds & Overrides:**
- **Pass:** Weighted Score `>= 7.0` (with no critical overrides)
- **Needs Improvement:** Weighted Score `4.0 – 6.99` *(stored as `PARTIAL` in API enum for backward compatibility)*
- **Fail:** Weighted Score `< 4.0`, **OR** `hallucination_level == severe`, **OR** critical factual inaccuracy (`accuracy < 2.5`)

---

## Project Structure

```
ai-response-validator/
├── backend/
│   ├── main.py                         # FastAPI application entry point
│   ├── config.py                       # Pydantic-settings & dimension weights
│   ├── api/routes.py                   # REST endpoints (sync, async, upload, batch, KB)
│   ├── database/db.py                  # SQLAlchemy async SQLite storage
│   ├── schemas/models.py               # Pydantic v2 models (Evaluation, Batch, Dimension)
│   └── services/
│       ├── embedding_service.py        # SentenceTransformers (all-MiniLM-L6-v2)
│       ├── vector_store_service.py     # ChromaDB persistent vector store
│       ├── kb_ingestion_service.py     # TruthfulQA + SQuAD ingestion & chunking
│       ├── rag_retrieval_service.py    # Semantic evidence retrieval
│       ├── gemini_service.py           # Gemini LLM-as-a-Judge & structured parser
│       ├── verdict_agent.py            # Weighted Verdict Agent & reasoning synthesis
│       ├── batch_service.py            # CSV validation, batch runner & summary stats
│       ├── pdf_report_service.py       # ReportLab structured PDF report generator
│       └── evaluation_orchestrator.py  # Multi-agent pipeline coordinator
├── frontend/
│   ├── app.py                          # Streamlit multi-page app & glassmorphic theme
│   ├── config.py                       # Backend API URL configuration
│   └── pages/
│       ├── dashboard.py                # Overview HUD & architecture workflow
│       ├── submit_evaluation.py        # Single evaluation form & per-dimension results
│       ├── batch_evaluation.py         # CSV batch upload, live progress & PDF/CSV export
│       ├── scoring_dashboard.py        # Plotly analytics dashboard & PDF export (M4.1)
│       ├── view_results.py             # Historical audit logs & dimension breakdown
│       ├── knowledge_base.py           # KB build & semantic retrieval tester
│       └── settings.py                 # System configuration guide
├── data/
│   ├── benchmark_testset.json          # 25 curated TruthfulQA/SQuAD/custom benchmark cases
│   ├── system_a_grounded_responses.csv # Two-system demo: Grounded RAG Assistant
│   ├── system_b_hallucinating_responses.csv # Two-system demo: Unverified Baseline
│   ├── chroma_db/                      # ChromaDB persistent storage (gitignored)
│   └── submissions/                    # SQLite database (gitignored)
├── docs/
│   ├── FINAL_PROJECT_REPORT.md         # Complete M1–M4 project report
│   ├── TWO_SYSTEM_EVALUATION.md        # Comparative 2-system evaluation results
│   └── MILESTONE_2_VALIDATION_REPORT.md # 25-case live benchmark validation report
├── tests/
│   ├── test_kb_ingestion.py            # Chunking & cleaning tests
│   ├── test_schemas.py                 # Input & schema validation tests
│   ├── test_orchestrator.py            # Pipeline & scoring tests (mocked LLM)
│   ├── test_milestone2_agents.py       # M2.1–M2.4 agent & benchmark tests
│   ├── test_milestone3.py              # M3.1–M3.4 completeness, verdict & batch tests
│   ├── test_milestone4.py              # M4.1–M4.3 dashboard, PDF export & E2E tests
│   └── test_api_endpoints.py           # FastAPI endpoint tests
├── run_agent_validation.py             # 25-case benchmark validation runner
├── run_two_system_comparison.py        # Two-system comparative demo runner (M4.4)
├── ARCHITECTURE.md                     # System architecture documentation
├── requirements.txt
├── runtime.txt                         # Python 3.11.9
├── start_backend.bat                   # Windows backend launcher
├── start_frontend.bat                  # Windows frontend launcher
└── README.md
```

---

## Technology Stack

| Component | Technology |
|---|---|
| **Frontend** | Streamlit (Dark Glassmorphic UI), Plotly + Pandas |
| **Backend** | FastAPI + Uvicorn |
| **Validation** | Pydantic v2 + `pydantic-settings` |
| **LLM Judge** | Google Gemini (`google-genai` SDK, `gemini-flash-lite-latest`) |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`, 384-dim) |
| **Vector DB** | ChromaDB (Cosine similarity) |
| **Database** | SQLite + SQLAlchemy (async) |
| **Datasets** | TruthfulQA + SQuAD v1 (Hugging Face `datasets`) |
| **Testing** | Pytest |

---

## Installation & Setup

### 1. Clone & Install
```bash
git clone https://github.com/ralhanayushi/ai-response-validation-with-hallucination-detection.git
cd ai-response-validation-with-hallucination-detection
pip install -r requirements.txt
```

### 2. Configure Environment
Create `.env` from `.env.example` and add your Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-flash-lite-latest
```

### 3. Run the Application
**Option A — Windows Batch Scripts:**
Double-click `start_backend.bat`, then `start_frontend.bat`.

**Option B — Two Terminals:**
```bash
# Terminal 1 — Backend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend
python -m streamlit run frontend/app.py
```

- **Frontend UI:** http://localhost:8501
- **Swagger API Docs:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/api/v1/health

---

## Running Tests

```bash
python -m pytest tests/test_milestone4.py tests/test_milestone3.py tests/test_milestone2_agents.py tests/test_orchestrator.py tests/test_schemas.py tests/test_kb_ingestion.py -v
```
All **51 unit & integration tests** pass (Gemini calls are mocked in unit tests).

To run the 25-case live benchmark validation against Gemini:
```bash
python run_agent_validation.py
```

To run the two-system comparative demonstration (Milestone 4.4):
```bash
python run_two_system_comparison.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | System health & configuration check |
| `POST` | `/api/v1/evaluate/sync` | Submit and evaluate synchronously |
| `POST` | `/api/v1/evaluate` | Submit evaluation (background async) |
| `POST` | `/api/v1/evaluate/batch` | Upload CSV for automated batch evaluation (M3.4) |
| `POST` | `/api/v1/evaluate/batch/report/pdf` | Export structured PDF summary report (M4.2) |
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


