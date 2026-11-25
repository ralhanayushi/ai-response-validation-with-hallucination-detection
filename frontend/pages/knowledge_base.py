"""Knowledge Base management page — M1.4 & RAG Grounding."""
import streamlit as st
import httpx
from frontend.config import API_BASE


def render():
    st.markdown("""
        <div style="margin-bottom: 1.8rem;">
            <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 9999px; padding: 0.3rem 0.85rem; margin-bottom: 0.8rem;">
                <span style="font-size: 0.8rem;">📚</span>
                <span style="font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #7dd3fc;">
                    RAG Ground-Truth Repository
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0; font-size: 2.4rem;">
                Reference <span class="gradient-text-purple">Knowledge Base</span>
            </h1>
            <p class="subtitle-muted" style="margin-top: 0.5rem; margin-bottom: 1.2rem;">
                Curated truth repository indexing TruthfulQA (817 falsehood-testing questions) and SQuAD v1 into ChromaDB dense vector store for semantic retrieval.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ── Current Status ───────────────────────────────────────
    try:
        resp = httpx.get(f"{API_BASE}/kb/stats", timeout=10)
        if resp.status_code == 200:
            stats = resp.json()
            total = stats.get("total_chunks", 0)
            datasets = stats.get("datasets", {})
            truthful_c = datasets.get("truthfulqa", 0)
            squad_c = datasets.get("squad", 0)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-title">Total Indexed Chunks</div>
                        <div class="stat-val">{total:,}</div>
                        <div style="font-size: 0.76rem; color: #64748b; margin-top: 0.3rem;">384-dim all-MiniLM-L6-v2</div>
                    </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-title">TruthfulQA Chunks</div>
                        <div class="stat-val" style="color: #a855f7;">{truthful_c:,}</div>
                        <div style="font-size: 0.76rem; color: #64748b; margin-top: 0.3rem;">Misconceptions & Myths</div>
                    </div>
                """, unsafe_allow_html=True)
            with c3:
                st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-title">SQuAD v1 Chunks</div>
                        <div class="stat-val" style="color: #38bdf8;">{squad_c:,}</div>
                        <div style="font-size: 0.76rem; color: #64748b; margin-top: 0.3rem;">Stanford Wikipedia Corpus</div>
                    </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("⚠️ Could not fetch KB telemetry from backend.")
    except Exception:
        st.error("❌ Backend server not reachable on port 8000.")

    st.write("")

    # ── Interactive Semantic Retrieval Test ──────────────────
    st.markdown("""
        <div class="glass-card" style="padding: 1.6rem; margin-top: 1rem;">
            <div style="font-size: 1.2rem; font-weight: 700; color: #ffffff; margin-bottom: 0.4rem; display: flex; align-items: center; gap: 0.5rem;">
                <span>🔎</span> Live Semantic Retrieval Playground (Top-K)
            </div>
            <p style="font-size: 0.88rem; color: #94a3b8; margin-bottom: 1rem;">
                Test how the RAG embedding pipeline translates queries into dense vector coordinates and pulls closest semantic neighbors.
            </p>
    """, unsafe_allow_html=True)

    test_question = st.text_input(
        "Enter a test query to search the vector index:",
        placeholder="e.g. What is the speed of light in vacuum?",
    )

    t_col1, t_col2 = st.columns([3, 1])
    with t_col1:
        top_k = st.slider("Number of retrieved chunks (Top-K)", 1, 10, 5)
    with t_col2:
        st.write("")
        st.write("")
        retrieve_btn = st.button("🔍 Search ChromaDB", use_container_width=True)

    if retrieve_btn and test_question:
        with st.spinner("Searching ChromaDB semantic index..."):
            try:
                resp = httpx.post(
                    f"{API_BASE}/kb/retrieve",
                    json={"question": test_question, "top_k": top_k},
                    timeout=30,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    chunks = data.get("chunks", [])
                    st.success(f"✅ Retrieved {len(chunks)} relevant evidence chunks:")
                    for i, chunk in enumerate(chunks, 1):
                        with st.expander(f"Chunk #{i} [{chunk.get('dataset','?').upper()}] Cosine Similarity: {chunk.get('score',0):.4f}"):
                            st.write(chunk.get("text", ""))
                            if chunk.get("question"):
                                st.caption(f"Source Prompt: {chunk['question']}")
                            if chunk.get("answer"):
                                st.caption(f"Source Answer: {chunk['answer']}")
                elif resp.status_code == 503:
                    st.warning("⚠️ Knowledge base is currently empty. Build it below first.")
                else:
                    st.error(f"Retrieval error: {resp.text[:200]}")
            except Exception as exc:
                st.error(f"❌ Error: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Build / Ingestion Section ────────────────────────────
    st.write("")
    st.markdown("""
        <div class="glass-card" style="padding: 1.6rem;">
            <div style="font-size: 1.2rem; font-weight: 700; color: #ffffff; margin-bottom: 0.4rem; display: flex; align-items: center; gap: 0.5rem;">
                <span>🚀</span> Benchmark Ingestion Engine
            </div>
            <p style="font-size: 0.88rem; color: #94a3b8; margin-bottom: 1rem;">
                Downloads TruthfulQA & SQuAD datasets directly from HuggingFace, breaks passages into 400-char chunks (80 overlap), and computes normalized embeddings.
            </p>
    """, unsafe_allow_html=True)

    force_reindex = st.checkbox("Force full re-index (rebuilds ChromaDB from scratch)", value=False)
    if st.button("⚡ Start Ingestion Pipeline", use_container_width=True):
        with st.spinner("Building knowledge base... Downloading & generating embeddings (takes ~2–4 minutes):"):
            try:
                resp = httpx.post(
                    f"{API_BASE}/kb/build/sync",
                    params={"force_reindex": str(force_reindex).lower()},
                    timeout=600,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(f"✅ Ingestion complete! Total chunks indexed: **{result.get('total_chunks', 0):,}**")
                    st.rerun()
                else:
                    st.error(f"Build failed: {resp.text[:300]}")
            except Exception as exc:
                st.error(f"❌ Error: {exc}")

    st.markdown("</div>", unsafe_allow_html=True)
