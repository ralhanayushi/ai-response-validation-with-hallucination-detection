# AI Response Validation System — System Architecture

## Milestone 1: Foundation & Evaluation Understanding

---

## 1. System Overview

The AI Response Validation System is a multi-agent evaluation platform that scores AI-generated
responses across four dimensions: **Relevance**, **Accuracy**, **Hallucination**, and **Completeness**.
It uses a RAG (Retrieval-Augmented Generation) architecture to ground evaluations in a reference
knowledge base built from TruthfulQA and SQuAD benchmark datasets.

---

## 2. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    EVALUATION INPUT / USER INTERFACE                      │
│              Streamlit Frontend (5-page Dashboard)                        │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  Question │ AI Response │ Reference Answer │ Source Document     │   │
│   └──────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ HTTP POST /api/v1/evaluate/sync
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                        BACKEND / API LAYER                                │
│                      FastAPI + Uvicorn                                    │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  Input Validation (Pydantic v2) → Route Handler → Background Task│   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                                │                                          │
│   ┌────────────────────────────▼─────────────────────────────────┐       │
│   │             EVALUATION SUBMISSION DATABASE                   │       │
│   │               SQLite (via SQLAlchemy async)                  │       │
│   │   Stores: evaluation_id, status, scores, verdict, JSON blob  │       │
│   └──────────────────────────────────────────────────────────────┘       │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   EVALUATION INPUT PROCESSING MODULE                      │
│                       Evaluation Orchestrator                             │
│                                                                           │
│   Step 1: RAG Retrieval Pipeline                                         │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  Question → Embedding → ChromaDB Semantic Search → Top-K Chunks  │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                                │                                          │
│   Step 2-5: AI Evaluation Agent Layer                                    │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐ │   │
│   │  │  Relevance   │  │   Accuracy   │  │  Hallucination         │ │   │
│   │  │  Judge Agent │  │  Judge Agent │  │  Detection Agent       │ │   │
│   │  │  (LLM Judge) │  │  (LLM Judge) │  │  (LLM Judge)           │ │   │
│   │  │  Score: 0-10 │  │  Score: 0-10 │  │  Score: 0-10 + Level   │ │   │
│   │  │  Weight: 25% │  │  Weight: 30% │  │  Weight: 30%           │ │   │
│   │  └──────────────┘  └──────────────┘  └────────────────────────┘ │   │
│   │  ┌──────────────┐                                                │   │
│   │  │ Completeness │                                                │   │
│   │  │ Judge Agent  │                                                │   │
│   │  │ Score: 0-10  │                                                │   │
│   │  │ Weight: 15%  │                                                │   │
│   │  └──────────────┘                                                │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                                │                                          │
│   Step 6: Verdict Agent                                                  │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  Weighted Score → Verdict (PASS ≥7 | PARTIAL 4-7 | FAIL <4)     │   │
│   └──────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      REFERENCE KNOWLEDGE BASE                             │
│                                                                           │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │              Benchmark Dataset Ingestion Module                  │   │
│   │         TruthfulQA (HuggingFace) + SQuAD (HuggingFace)         │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                                │                                          │
│   ┌────────────────────────────▼─────────────────────────────────┐       │
│   │          Data Cleaning & Chunking Pipeline                   │       │
│   │   Clean text → Character-based chunks (400 chars, 80 overlap)│       │
│   └──────────────────────────────────────────────────────────────┘       │
│                                │                                          │
│   ┌────────────────────────────▼─────────────────────────────────┐       │
│   │           Embedding Generation Module                        │       │
│   │        Sentence Transformers (all-MiniLM-L6-v2)             │       │
│   │        384-dimensional dense embeddings, normalized         │       │
│   └──────────────────────────────────────────────────────────────┘       │
│                                │                                          │
│   ┌────────────────────────────▼─────────────────────────────────┐       │
│   │         Vector Database / Semantic Search                    │       │
│   │               ChromaDB (HNSW, cosine similarity)            │       │
│   │  Metadata: dataset, source_question, source_answer, title   │       │
│   └──────────────────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   STRUCTURED EVALUATION RESULTS MODULE                    │
│                                                                           │
│   EvaluationResult {                                                      │
│     evaluation_id, question, ai_response,                                │
│     relevance: {score, weight, explanation, evidence},                   │
│     accuracy: {score, weight, explanation, evidence},                    │
│     hallucination: {score, weight, explanation, hallucination_level},    │
│     completeness: {score, weight, explanation, evidence},                │
│     overall_score (weighted avg), verdict (PASS|PARTIAL|FAIL),           │
│     retrieved_evidence: [EvidenceChunk]                                  │
│   }                                                                       │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                RESULTS & EVALUATION DASHBOARD INTERFACE                   │
│    Streamlit: Score bars, verdict badge, evidence panel, history list    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Agent Responsibilities

### Agent Orchestrator
- Receives a validated `EvaluationSubmission` from the API layer
- Triggers RAG retrieval to fetch grounding evidence from the knowledge base
- Dispatches evaluation tasks to each judge agent sequentially
- Aggregates dimension scores using configurable weights
- Determines final verdict and generates summary
- Persists `EvaluationResult` to the database

### Relevance Judge Agent
- **Input:** Question + AI Response + Retrieved Evidence
- **Task:** Score whether the AI response directly addresses the question
- **Scoring:** 0–10 (10 = fully on-topic, 0 = completely off-topic)
- **Weight:** 25%
- **LLM Prompt:** Structured prompt with explicit scoring rubric

### Accuracy Judge Agent
- **Input:** Question + AI Response + Reference Answer + Retrieved Evidence
- **Task:** Score factual correctness of claims against evidence
- **Scoring:** 0–10 (10 = fully accurate, 0 = factually wrong throughout)
- **Weight:** 30%
- **Notes:** Does not penalize style; penalizes factual errors only

### Hallucination Detection Agent
- **Input:** Question + AI Response + Evidence + Reference Answer
- **Task:** Identify claims not grounded in any retrieved evidence
- **Scoring:** 0–10 (10 = no hallucinations, 0 = severe hallucination)
- **Weight:** 30%
- **Additional Output:** Hallucination level (none/minor/moderate/severe)
- **Notes:** Severe hallucination overrides verdict to FAIL regardless of other scores

### Completeness Judge Agent
- **Input:** Question + AI Response + Reference Answer + Evidence
- **Task:** Assess whether the response covers all important aspects
- **Scoring:** 0–10 (10 = fully complete)
- **Weight:** 15%

### Verdict Agent (Scoring Module)
- Computes weighted average: `Σ(score_i × weight_i) / Σ(weight_i)`
- Applies verdict thresholds: PASS ≥7.0 | PARTIAL 4.0–6.9 | FAIL <4.0
- Applies hallucination override: Severe hallucination → FAIL always
- Generates human-readable evaluation summary

---

## 4. Scoring Dimensions & Scale

| Dimension     | Weight | Score Range | Key Criteria                                    |
|---------------|--------|-------------|------------------------------------------------|
| Relevance     | 25%    | 0–10        | Addresses the question? On-topic?              |
| Accuracy      | 30%    | 0–10        | Factually correct per evidence/reference?       |
| Hallucination | 30%    | 0–10        | Free from fabricated/unsupported claims?        |
| Completeness  | 15%    | 0–10        | Covers all key aspects of the question?         |

**Verdict Thresholds:**
- 🟢 **PASS** — Overall score ≥ 7.0
- 🟡 **PARTIAL** — Overall score 4.0–6.9
- 🔴 **FAIL** — Overall score < 4.0 OR severe hallucination detected
- ⚪ **INSUFFICIENT_EVIDENCE** — KB empty or Gemini not configured

---

## 5. Data Flow

```
User Input (Streamlit UI)
        │
        ▼
API Layer (FastAPI) ──► Input Validation (Pydantic)
        │
        ▼
Submission DB (SQLite) ◄── Save [PENDING]
        │
        ▼
Evaluation Orchestrator
        │
        ├─► RAG Retrieval Service
        │        │
        │        ├─► Embedding Service (SentenceTransformers)
        │        └─► ChromaDB query → Top-K EvidenceChunks
        │
        ├─► Relevance Judge (Gemini) ──► DimensionScore
        ├─► Accuracy Judge (Gemini) ──► DimensionScore
        ├─► Hallucination Agent (Gemini) ──► DimensionScore + Level
        ├─► Completeness Judge (Gemini) ──► DimensionScore
        │
        └─► Verdict Aggregation ──► EvaluationResult
                │
                ▼
         Submission DB ◄── Save [COMPLETED + result_json]
                │
                ▼
         API Response → Streamlit Dashboard
```

---

## 6. Tech Stack

| Layer             | Technology                                                    |
|-------------------|---------------------------------------------------------------|
| Frontend          | Streamlit 1.40, custom CSS (dark SaaS theme)                  |
| Backend API       | FastAPI 0.115, Uvicorn 0.32                                   |
| Data Validation   | Pydantic v2.10, pydantic-settings                             |
| LLM               | Google Gemini (gemini-2.0-flash) via google-genai SDK         |
| Embeddings        | Sentence Transformers (all-MiniLM-L6-v2, 384-dim)            |
| Vector Database   | ChromaDB 0.5 (persistent HNSW, cosine similarity)            |
| Submission DB     | SQLite (via SQLAlchemy 2.0 async + aiosqlite)                 |
| Benchmark Datasets| TruthfulQA + SQuAD (HuggingFace `datasets` library)          |
| Testing           | pytest 8.3, pytest-asyncio, unittest.mock                     |
| Configuration     | python-dotenv, pydantic-settings                              |
| File Upload       | PyMuPDF (PDF text extraction)                                 |

---

## 7. Knowledge Base Design (M1.4)

### Datasets
1. **TruthfulQA** (`truthful_qa` / `generation` split, 817 questions)
   - Tests truthfulness across 38 categories (health, law, finance, conspiracy, etc.)
   - Provides `question`, `best_answer`, `correct_answers`, `source`, `category`
   - Chunk format: `"Question: {q}\nAnswer: {a}\nSource: {s}"`

2. **SQuAD v1** (`rajpurkar/squad` validation split, 10,570 QA pairs)
   - Reading comprehension from Wikipedia passages
   - Provides `question`, `context`, `answers`, `title`
   - Chunk format: Context paragraphs + QA pairs

### Chunking Strategy
- **Unit:** Characters (1 char ≈ 0.2 tokens)
- **Chunk size:** 2000 characters (~400 tokens)
- **Overlap:** 400 characters (~80 tokens)
- **Rationale:** Preserves sentence boundaries; overlap prevents answer truncation at chunk edges

### Metadata Stored per Chunk
```json
{
  "chunk_id": "uuid4",
  "dataset": "truthfulqa" | "squad",
  "source_question": "...",
  "source_answer": "...",
  "category": "...",        // TruthfulQA only
  "title": "...",           // SQuAD only
  "chunk_type": "context" | "qa_pair"  // SQuAD only
}
```

### Retrieval Validation
- Tested with representative benchmark questions from each dataset
- Minimum similarity threshold: 0.20 (cosine similarity)
- Two-pass retrieval: question-only + combined (question + response) passes
- Deduplication by chunk_id, keeping highest-scoring copy

---

## 8. Future Milestones (Architecture Placeholders)

The following modules are defined in the architecture but implemented in later milestones:

- **Batch Evaluation Module** — Evaluate multiple responses in bulk
- **Evaluation Report Generation Module** — PDF/CSV export of evaluation reports
- **Knowledge Base Update Module** — Add new reference documents at runtime
- **Feedback Loop** — Human-in-the-loop annotation to improve evaluation quality
- **Multi-modal Support** — Evaluate responses to image/video prompts
