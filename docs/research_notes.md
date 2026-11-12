# Milestone 1 Research Notes
# AI Response Validation System with Hallucination Detection
# Infosys Springboard Internship

---

## M1.1 — Research & Technical Understanding

### 1. LLM Evaluation Techniques

Modern LLM evaluation falls into three categories:

#### 1.1 Reference-Based Metrics
- **BLEU / ROUGE / METEOR**: Compare token n-gram overlap between generated and reference text.
  - Limitation: Poor correlation with human judgments; penalizes valid paraphrases.
- **BERTScore**: Uses BERT embeddings to compare semantic similarity.
  - Better correlation with human judgments than BLEU/ROUGE.

#### 1.2 Reference-Free / LLM-as-a-Judge
- Use a powerful LLM (e.g., GPT-4, Gemini) as an evaluator to score responses.
- Prompts specify rubrics: "Score relevance from 0-10. Explain your reasoning."
- **Key paper:** "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (Zheng et al., 2023)
- Advantages: Nuanced, handles open-ended tasks, generalizable.
- Limitations: LLM bias, inconsistency, potential for self-preference.
- Mitigation: Use structured output formats, explicit rubrics, chain-of-thought reasoning.

#### 1.3 Human Evaluation
- Gold standard but expensive and slow.
- Used to validate automated evaluators.

---

### 2. Hallucination Detection Methods

Hallucinations are factually incorrect or fabricated statements presented confidently by LLMs.

#### 2.1 Types of Hallucinations
- **Factual hallucination**: Incorrect facts (e.g., wrong dates, names, statistics).
- **Faithfulness hallucination**: Generated text not supported by input context (RAG context).
- **Extrinsic hallucination**: Information outside the provided context.
- **Intrinsic hallucination**: Directly contradicts the provided source.

#### 2.2 Detection Approaches
1. **RAG-based grounding**: Retrieve reference evidence; compare claims against retrieved chunks.
   - Our approach: ChromaDB + SentenceTransformers for retrieval.
2. **NLI (Natural Language Inference)**: Use entailment models to check if claim is entailed by evidence.
   - Tools: HuggingFace `cross-encoder/nli-deberta-v3-base`.
3. **Factuality probing**: Query external knowledge bases (Wikipedia, Wikidata) for verification.
4. **Self-consistency**: Ask LLM same question multiple ways; hallucinated facts are inconsistent.
5. **LLM-as-a-Judge**: Ask a separate LLM to identify claims not grounded in evidence.
   - Our approach: Gemini hallucination judge with structured prompt.

#### 2.3 Key Datasets for Hallucination Evaluation
- **TruthfulQA** (Lin et al., 2021): 817 adversarial questions testing truthfulness.
- **HaluEval** (Ji et al., 2023): 35,000 hallucinated samples in QA, dialogue, summarization.
- **FActScoring**: Atomic fact-level evaluation for biography generation.

---

### 3. RAG (Retrieval-Augmented Generation) Architecture

RAG augments LLMs with retrieved external knowledge to reduce hallucinations and improve accuracy.

#### 3.1 Core Components
1. **Indexing phase**: Documents → chunks → embeddings → vector store
2. **Retrieval phase**: Query → embedding → semantic search → top-k chunks
3. **Generation phase**: LLM(query + retrieved chunks) → grounded response

#### 3.2 Embedding Models
- **all-MiniLM-L6-v2**: 384-dim, fast, good general performance. **Our choice.**
- **text-embedding-ada-002**: OpenAI, 1536-dim, strong performance.
- **e5-large-v2**: Microsoft, strong retrieval benchmark scores.

#### 3.3 Vector Databases
- **ChromaDB**: Lightweight, embedded/server, Python-native. **Our choice for M1.**
- **FAISS**: Facebook AI Similarity Search, in-memory, production-grade.
- **Weaviate / Qdrant / Pinecone**: Cloud-native, production vector DBs.

#### 3.4 Retrieval Strategies
- **Dense retrieval**: Semantic similarity via embeddings (our approach).
- **Sparse retrieval**: BM25/TF-IDF keyword matching.
- **Hybrid retrieval**: Combine dense + sparse via RRF (Reciprocal Rank Fusion).

#### 3.5 Chunking Strategies
| Strategy | Pros | Cons |
|----------|------|------|
| Fixed size (chars) | Simple, consistent | May split sentences |
| Sentence-based | Semantic integrity | Variable chunk sizes |
| Semantic chunking | Best coherence | Computationally expensive |
| Hierarchical | Multi-granular | Complex |

**Our choice:** Character-based with overlap (400 chars, 80 overlap). Simple and effective.

---

### 4. Evaluation Frameworks

#### 4.1 RAGAS (RAG Assessment)
- **GitHub:** https://github.com/explodinggradients/ragas
- Evaluates RAG pipelines on 4 metrics:
  - **Faithfulness**: Are generated claims supported by retrieved context?
  - **Answer Relevancy**: How relevant is the answer to the question?
  - **Context Precision**: How precise/relevant are retrieved chunks?
  - **Context Recall**: Does retrieved context cover the ground truth?
- **Our adaptation:** Similar structure but applied to validating *any* AI response (not just RAG-generated ones), using benchmark KB as reference.

#### 4.2 TruLens
- **GitHub:** https://github.com/truera/trulens
- LLM observability and evaluation framework.
- Uses LLM-as-a-Judge with predefined feedback functions.
- Key feedback: `qs_relevance`, `groundedness`, `qa_relevance`.
- **Our adaptation:** Similar multi-dimension scoring approach with Gemini as judge.

#### 4.3 LangChain Evaluation (for reference)
- `QAEvalChain` for correctness evaluation.
- `CriteriaEvalChain` for custom rubric-based evaluation.

#### 4.4 DeepEval
- Hallucination, faithfulness, answer relevancy, contextual recall metrics.
- Supports Gemini as LLM judge.

---

### 5. Public QA Benchmark Datasets

#### 5.1 TruthfulQA (Lin et al., 2021)
- **Paper:** https://arxiv.org/abs/2109.07958
- **HuggingFace:** `truthful_qa` / generation split
- **Size:** 817 questions
- **Purpose:** Test AI systems' tendency to produce false but human-plausible answers
- **Categories:** Health, Law, Finance, Conspiracy, Misconceptions, Superstitions, etc.
- **Format:** `{question, best_answer, correct_answers, incorrect_answers, source, category}`
- **Usefulness for us:** Ground-truth answers for accuracy evaluation; adversarial questions for hallucination detection testing.

#### 5.2 SQuAD v1 (Rajpurkar et al., 2016)
- **Paper:** https://arxiv.org/abs/1606.05250
- **HuggingFace:** `rajpurkar/squad`
- **Size:** 107,785 QA pairs from 536 Wikipedia articles
- **Purpose:** Machine reading comprehension benchmark
- **Format:** `{question, context, answers: {text, answer_start}, title, id}`
- **Usefulness for us:** Context paragraphs provide dense reference knowledge; grounded answer extraction tests retrieval quality.

#### 5.3 Natural Questions (NQ)
- Google's open-domain QA dataset from real user queries + Wikipedia answers.
- 307,373 training examples; real-world distribution.
- Planned for M2 expansion.

#### 5.4 HotpotQA
- Multi-hop reasoning questions requiring information from multiple Wikipedia articles.
- Useful for testing cross-document reasoning capabilities (M3).

---

### 6. Technology Choices & Justifications

| Technology | Chosen | Reason |
|------------|--------|--------|
| LLM | Gemini 2.0 Flash | Google's latest, fast inference, strong reasoning, free tier available |
| Embeddings | all-MiniLM-L6-v2 | Lightweight (22M params), fast CPU inference, good benchmark scores |
| Vector DB | ChromaDB | Simple Python-native setup, persistent HNSW, no external service needed |
| Backend | FastAPI | Async, automatic OpenAPI docs, Pydantic integration, production-grade |
| Frontend | Streamlit | Rapid prototyping, good component library, chat/form support |
| Evaluation methodology | LLM-as-a-Judge | Most nuanced, handles open-ended evaluation, RAGAS-inspired dimensions |

---

### 7. Scoring Methodology Justification

**Why weighted average over simple sum?**
- Different dimensions have different importance for safety/quality assessment.
- Hallucination (30%) and accuracy (30%) are weighted highest because false information is the most harmful output.
- Relevance (25%) is important but doesn't indicate factuality.
- Completeness (15%) is a quality-of-life dimension, least critical for safety.

**Why not use statistically calibrated probabilities?**
- LLM "confidence" scores are not statistically calibrated probabilities.
- We label the indicator as "evidence strength" (not probability).
- True calibration requires training on human-annotated datasets (future work).

**Why PASS ≥ 7.0?**
- In educational and professional evaluation (similar to academic grading), 70% (7/10) is a commonly accepted threshold for satisfactory performance.
- Gives tolerance for minor imperfections while rejecting clearly problematic responses.

---

### 8. Implementation Strategy

**Phase 1 (M1 — Foundation):**
1. Set up project structure, dependencies, configuration ✅
2. Implement evaluation input module with Pydantic validation ✅
3. Build KB ingestion from TruthfulQA + SQuAD ✅
4. Implement ChromaDB vector store with SentenceTransformers ✅
5. Set up RAG retrieval pipeline ✅
6. Implement 4-agent evaluation pipeline with Gemini ✅
7. Build FastAPI backend and Streamlit frontend ✅

**Phase 2 (M2 — Agent Refinement):**
1. Improve prompts with chain-of-thought reasoning
2. Add NLI-based hallucination detection (cross-encoder)
3. Implement batch evaluation
4. Add evaluation result comparison and analytics

**Phase 3 (M3 — Production):**
1. PDF report export
2. API key management UI
3. Custom dataset upload
4. Performance optimization (embedding caching, async agents)

---
