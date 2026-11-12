"""Knowledge Base management page — M1.4."""
import streamlit as st
import httpx

API_BASE = "http://localhost:8000/api/v1"


def render():
    st.title("📚 Reference Knowledge Base")
    st.markdown(
        "Build and manage the semantic knowledge base from public QA benchmark datasets "
        "(TruthfulQA, SQuAD) for RAG-grounded evaluation."
    )
    st.divider()

    # Current stats
    st.subheader("📈 Current Knowledge Base Status")
    try:
        resp = httpx.get(f"{API_BASE}/kb/stats", timeout=10)
        if resp.status_code == 200:
            stats = resp.json()
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Chunks", f"{stats.get('total_chunks', 0):,}")
            with col2:
                datasets = stats.get("datasets", {})
                st.metric("TruthfulQA Chunks", f"{datasets.get('truthfulqa', 0):,}")
            with col3:
                st.metric("SQuAD Chunks", f"{datasets.get('squad', 0):,}")
            st.caption(f"Embedding Model: `{stats.get('embedding_model', 'N/A')}`")
            st.caption(f"Collection: `{stats.get('collection_name', 'N/A')}`")
        else:
            st.warning("Could not fetch KB stats from backend.")
    except Exception:
        st.error("❌ Backend not reachable.")

    st.divider()

    # Build section
    st.subheader("🏗️ Build Knowledge Base")
    st.markdown(
        "This will download **TruthfulQA** and **SQuAD** from Hugging Face, "
        "clean and chunk the data, generate embeddings, and index them into ChromaDB."
    )

    col1, col2 = st.columns(2)
    with col1:
        force_reindex = st.checkbox(
            "Force re-index (delete existing)", value=False,
            help="Delete all existing chunks and rebuild from scratch."
        )
    with col2:
        st.caption("⚠️ Re-indexing deletes ALL existing KB data.")

    if st.button("🚀 Build Knowledge Base Now", use_container_width=True):
        with st.spinner("⏳ Building knowledge base... This may take 2–5 minutes on first run."):
            try:
                resp = httpx.post(
                    f"{API_BASE}/kb/build/sync",
                    params={"force_reindex": str(force_reindex).lower()},
                    timeout=600,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    st.success(
                        f"✅ Knowledge base built! Total chunks: **{result.get('total_chunks', 0):,}**"
                    )
                    ds = result.get("dataset_counts", {})
                    for ds_name, count in ds.items():
                        st.write(f"  • **{ds_name}**: {count:,} chunks")
                    if result.get("skipped"):
                        st.warning(f"Skipped datasets: {result['skipped']}")
                    st.rerun()
                else:
                    st.error(f"Build failed: {resp.text[:300]}")
            except httpx.ConnectError:
                st.error("❌ Cannot connect to backend.")
            except Exception as exc:
                st.error(f"❌ Error: {exc}")

    st.divider()

    # Retrieval test
    st.subheader("🔎 Test Semantic Retrieval")
    test_question = st.text_input(
        "Enter a test question to retrieve evidence:",
        placeholder="e.g., What is the capital of France?",
    )
    top_k = st.slider("Number of results", 1, 10, 5)

    if st.button("🔍 Retrieve Evidence") and test_question:
        with st.spinner("Searching knowledge base..."):
            try:
                resp = httpx.post(
                    f"{API_BASE}/kb/retrieve",
                    json={"question": test_question, "top_k": top_k},
                    timeout=30,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    chunks = data.get("chunks", [])
                    st.success(f"Retrieved {len(chunks)} chunks.")
                    for i, chunk in enumerate(chunks, 1):
                        with st.expander(
                            f"#{i} [{chunk.get('dataset','?')}] Similarity: {chunk.get('score',0):.4f}"
                        ):
                            st.write(chunk.get("text", ""))
                            if chunk.get("question"):
                                st.caption(f"Source Q: {chunk['question']}")
                            if chunk.get("answer"):
                                st.caption(f"Source A: {chunk['answer']}")
                elif resp.status_code == 503:
                    st.warning("⚠️ Knowledge base is empty. Build it first.")
                else:
                    st.error(f"Error: {resp.text[:200]}")
            except Exception as exc:
                st.error(f"❌ {exc}")

    st.divider()
    st.subheader("📋 About the Datasets")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**🧠 TruthfulQA**
- 817 questions designed to test AI truthfulness
- Questions humans often answer incorrectly due to misconceptions
- Covers 38 categories: health, law, finance, conspiracy, etc.
- Used to test hallucination and factual accuracy
- [Paper](https://arxiv.org/abs/2109.07958) | [HF Dataset](https://huggingface.co/datasets/truthful_qa)
        """)
    with col2:
        st.markdown("""
**📖 SQuAD (Stanford QA Dataset)**
- 100,000+ QA pairs from Wikipedia articles
- Reading comprehension benchmark
- Each question grounded in a specific passage
- Used to test answer accuracy and evidence grounding
- [Paper](https://arxiv.org/abs/1606.05250) | [HF Dataset](https://huggingface.co/datasets/rajpurkar/squad)
        """)
