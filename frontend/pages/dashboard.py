"""Dashboard home page."""
import streamlit as st
import httpx
from frontend.config import API_BASE


def render():
    # ── Hero Banner ──────────────────────────────────────────
    st.markdown("""
        <div style="margin-bottom: 2rem;">
            <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(139, 92, 246, 0.12); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 9999px; padding: 0.35rem 0.9rem; margin-bottom: 1rem;">
                <span style="width: 7px; height: 7px; border-radius: 50%; background: #a855f7; display: inline-block; box-shadow: 0 0 10px #a855f7;"></span>
                <span style="font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #c4b5fd;">
                    Multi-Agent AI Evaluation Platform
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0; font-size: 2.8rem; line-height: 1.15;">
                AI Response Validation & <span class="gradient-text-purple">Hallucination Detection</span>
            </h1>
            <p class="subtitle-muted" style="max-width: 750px; margin-top: 0.8rem; font-size: 1.05rem;">
                Automated multi-agent LLM-as-a-judge system backed by RAG ground-truth retrieval, sentence-level claim verification, and deterministic quality scoring.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ── Fetch Backend Health ─────────────────────────────────
    health = {}
    try:
        resp = httpx.get(f"{API_BASE}/health", timeout=3)
        if resp.status_code == 200:
            health = resp.json()
    except Exception:
        pass

    backend_ok = bool(health)
    gemini_ok = health.get("gemini_configured", False)
    kb_ok = health.get("kb_indexed", False)
    kb_count = health.get("kb_chunk_count", 0)

    # ── Status HUD Cards ─────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        dot_color = "#10b981" if backend_ok else "#ef4444"
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-glow" style="background: {dot_color};"></div>
                <div class="stat-title">REST API Server</div>
                <div class="stat-val" style="display: flex; align-items: center; gap: 0.5rem; font-size: 1.5rem;">
                    <span style="width: 10px; height: 10px; border-radius: 50%; background: {dot_color}; box-shadow: 0 0 8px {dot_color};"></span>
                    <span>{"Operational" if backend_ok else "Offline"}</span>
                </div>
                <div style="font-size: 0.76rem; color: #64748b; margin-top: 0.4rem;">Port 8000 • FastAPI Uvicorn</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        dot_color = "#10b981" if gemini_ok else "#f59e0b"
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-glow" style="background: {dot_color};"></div>
                <div class="stat-title">Judge Model</div>
                <div class="stat-val" style="display: flex; align-items: center; gap: 0.5rem; font-size: 1.5rem;">
                    <span style="width: 10px; height: 10px; border-radius: 50%; background: {dot_color}; box-shadow: 0 0 8px {dot_color};"></span>
                    <span>{"Gemini Flash" if gemini_ok else "Unconfigured"}</span>
                </div>
                <div style="font-size: 0.76rem; color: #64748b; margin-top: 0.4rem;">google-genai SDK 1.0</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        dot_color = "#10b981" if kb_ok else "#f59e0b"
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-glow" style="background: {dot_color};"></div>
                <div class="stat-title">Knowledge Base</div>
                <div class="stat-val" style="display: flex; align-items: center; gap: 0.5rem; font-size: 1.5rem;">
                    <span style="width: 10px; height: 10px; border-radius: 50%; background: {dot_color}; box-shadow: 0 0 8px {dot_color};"></span>
                    <span>{"Active" if kb_ok else "Ready to Index"}</span>
                </div>
                <div style="font-size: 0.76rem; color: #64748b; margin-top: 0.4rem;">ChromaDB Vector Store</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="stat-box">
                <div class="stat-glow" style="background: #6366f1;"></div>
                <div class="stat-title">Indexed Evidence Chunks</div>
                <div class="stat-val" style="font-size: 1.5rem; color: #818cf8;">
                    {kb_count:,}
                </div>
                <div style="font-size: 0.76rem; color: #64748b; margin-top: 0.4rem;">TruthfulQA + SQuAD v1</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # ── Multi-Agent Evaluation Architecture Grid ─────────────
    st.markdown("""
        <div style="margin-bottom: 1rem;">
            <h3 style="margin: 0; font-size: 1.4rem; font-weight: 700; color: #ffffff;">
                🤖 Specialized Judge Agents
            </h3>
            <p style="color: #94a3b8; font-size: 0.9rem; margin-top: 0.3rem;">
                Four autonomous evaluation agents operating sequentially to prevent rate limits and score response quality.
            </p>
        </div>
    """, unsafe_allow_html=True)

    ac1, ac2, ac3, ac4 = st.columns(4)
    with ac1:
        st.markdown("""
            <div class="glass-card" style="padding: 1.3rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🎯</div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">Relevance</span>
                    <span class="pill-badge pill-purple">25% Weight</span>
                </div>
                <p style="font-size: 0.83rem; color: #94a3b8; line-height: 1.5; margin: 0;">
                    Measures question-response alignment on a 5-tier rubric. Catches off-topic evasions and fluff.
                </p>
            </div>
        """, unsafe_allow_html=True)

    with ac2:
        st.markdown("""
            <div class="glass-card" style="padding: 1.3rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">✅</div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">Accuracy</span>
                    <span class="pill-badge pill-green">30% Weight</span>
                </div>
                <p style="font-size: 0.83rem; color: #94a3b8; line-height: 1.5; margin: 0;">
                    Categorizes claims into verified vs contradictory statements against ground truth references.
                </p>
            </div>
        """, unsafe_allow_html=True)

    with ac3:
        st.markdown("""
            <div class="glass-card" style="padding: 1.3rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">🚨</div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">Hallucination</span>
                    <span class="pill-badge pill-red">30% Weight</span>
                </div>
                <p style="font-size: 0.83rem; color: #94a3b8; line-height: 1.5; margin: 0;">
                    Sentence-level claim extraction flags unsupported assertions. Severe hallucination forces FAIL.
                </p>
            </div>
        """, unsafe_allow_html=True)

    with ac4:
        st.markdown("""
            <div class="glass-card" style="padding: 1.3rem;">
                <div style="font-size: 2rem; margin-bottom: 0.5rem;">📋</div>
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                    <span style="font-weight: 700; color: #f8fafc; font-size: 1.05rem;">Completeness</span>
                    <span class="pill-badge pill-amber">15% Weight</span>
                </div>
                <p style="font-size: 0.83rem; color: #94a3b8; line-height: 1.5; margin: 0;">
                    Detects omissions and ensures all sub-questions and key dimensions are fully addressed.
                </p>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # ── How RAG & Evaluation Pipeline Works ──────────────────
    st.markdown("""
        <div class="glass-card" style="padding: 1.8rem; margin-top: 1rem;">
            <h4 style="margin: 0 0 1rem 0; font-size: 1.15rem; color: #ffffff; display: flex; align-items: center; gap: 0.5rem;">
                <span>🔄</span> End-to-End Pipeline Workflow
            </h4>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1.2rem;">
                <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 1.3rem; margin-bottom: 0.4rem;">1️⃣ Input</div>
                    <div style="font-weight: 600; color: #e2e8f0; font-size: 0.95rem;">Prompt Submission</div>
                    <p style="font-size: 0.8rem; color: #94a3b8; margin-top: 0.3rem;">Question + AI text received and validated via Pydantic v2 schemas.</p>
                </div>
                <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 1.3rem; margin-bottom: 0.4rem;">2️⃣ Retrieve</div>
                    <div style="font-weight: 600; color: #e2e8f0; font-size: 0.95rem;">RAG Grounding</div>
                    <p style="font-size: 0.8rem; color: #94a3b8; margin-top: 0.3rem;">384-dim dense vectors query ChromaDB for top-K verified benchmark passages.</p>
                </div>
                <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 1.3rem; margin-bottom: 0.4rem;">3️⃣ Audit</div>
                    <div style="font-weight: 600; color: #e2e8f0; font-size: 0.95rem;">Multi-Agent Scoring</div>
                    <p style="font-size: 0.8rem; color: #94a3b8; margin-top: 0.3rem;">Gemini judge agents analyze relevance, factual accuracy, and flag hallucinations.</p>
                </div>
                <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05); border-radius: 12px; padding: 1.2rem;">
                    <div style="font-size: 1.3rem; margin-bottom: 0.4rem;">4️⃣ Verdict</div>
                    <div style="font-weight: 600; color: #e2e8f0; font-size: 0.95rem;">Deterministic Score</div>
                    <p style="font-size: 0.8rem; color: #94a3b8; margin-top: 0.3rem;">Weighted composite (0-10) outputs PASS (≥7.0), NEEDS IMPROVEMENT, or FAIL verdict.</p>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

