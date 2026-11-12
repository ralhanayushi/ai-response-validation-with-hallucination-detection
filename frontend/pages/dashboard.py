"""Dashboard home page."""
import streamlit as st
import httpx

API_BASE = "http://localhost:8000/api/v1"


def render():
    st.title("🔍 AI Response Validation System")
    st.markdown("**Intelligent multi-agent hallucination detection & response evaluation platform.**")
    st.divider()

    # Try to get health from backend
    health = {}
    try:
        resp = httpx.get(f"{API_BASE}/health", timeout=3)
        if resp.status_code == 200:
            health = resp.json()
    except Exception:
        pass

    # Status indicators
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        backend_ok = bool(health)
        st.metric("Backend", "🟢 Online" if backend_ok else "🔴 Offline")
    with col2:
        gemini_ok = health.get("gemini_configured", False)
        st.metric("Gemini LLM", "🟢 Ready" if gemini_ok else "🟡 Not Configured")
    with col3:
        kb_ok = health.get("kb_indexed", False)
        st.metric("Knowledge Base", "🟢 Indexed" if kb_ok else "🟡 Empty")
    with col4:
        kb_count = health.get("kb_chunk_count", 0)
        st.metric("KB Chunks", f"{kb_count:,}")

    if not backend_ok:
        st.warning(
            "⚠️ Backend is offline. Start the backend with:\n"
            "```\npython -m uvicorn backend.main:app --reload\n```"
        )

    if not gemini_ok:
        st.info("💡 Add your `GEMINI_API_KEY` to `.env` to enable LLM-based evaluation.")

    st.divider()

    # How it works
    st.subheader("🧠 How It Works")
    cols = st.columns(3)
    steps = [
        ("1️⃣ Submit", "Provide a question, the AI response to evaluate, and optionally a reference answer or source document."),
        ("2️⃣ Retrieve", "The RAG pipeline searches TruthfulQA and SQuAD knowledge base for relevant grounding evidence."),
        ("3️⃣ Judge", "Four specialized LLM agents score Relevance, Accuracy, Hallucination, and Completeness independently."),
    ]
    for col, (title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)

    st.divider()

    # Evaluation dimensions
    st.subheader("📐 Evaluation Dimensions")
    dims = [
        ("🎯 Relevance", "Does the response address the question? Score 0–10.", "weight: 25%"),
        ("✅ Accuracy", "Are the claims factually correct per evidence? Score 0–10.", "weight: 30%"),
        ("🚨 Hallucination", "Any fabricated or unsupported claims? Score 0–10.", "weight: 30%"),
        ("📋 Completeness", "Does the response cover all aspects? Score 0–10.", "weight: 15%"),
    ]
    dcols = st.columns(4)
    for col, (title, desc, weight) in zip(dcols, dims):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)
            st.caption(weight)

    st.divider()
    st.markdown("**Quick Actions**")
    qcol1, qcol2, qcol3 = st.columns(3)
    with qcol1:
        if st.button("📝 Submit Evaluation", use_container_width=True):
            st.session_state["_nav"] = "📝 Submit Evaluation"
            st.rerun()
    with qcol2:
        if st.button("📚 Build Knowledge Base", use_container_width=True):
            st.session_state["_nav"] = "📚 Knowledge Base"
            st.rerun()
    with qcol3:
        if st.button("📊 View Past Results", use_container_width=True):
            st.session_state["_nav"] = "📊 View Results"
            st.rerun()
