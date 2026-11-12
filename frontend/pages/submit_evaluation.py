"""
Submit Evaluation Page — M1.3: Evaluation Input Module
Single interface for submitting question + AI response + optional reference.
"""
import json
import streamlit as st
import httpx

API_BASE = "http://localhost:8000/api/v1"


def render():
    st.title("📝 Submit Evaluation")
    st.markdown("Evaluate an AI-generated response for relevance, accuracy, hallucination, and completeness.")
    st.divider()

    with st.form("evaluation_form", clear_on_submit=False):
        st.subheader("Required Inputs")

        question = st.text_area(
            "🔹 Question *",
            placeholder="Enter the question that was posed to the AI system...",
            height=100,
            help="The original question the AI was asked to answer.",
        )

        ai_response = st.text_area(
            "🔹 AI-Generated Response *",
            placeholder="Paste the AI response you want to evaluate here...",
            height=200,
            help="The response from the AI system that needs to be validated.",
        )

        st.subheader("Optional Inputs")
        st.caption("Providing these improves evaluation accuracy.")

        col1, col2 = st.columns(2)
        with col1:
            reference_answer = st.text_area(
                "📌 Reference / Ground-Truth Answer (Optional)",
                placeholder="Paste the correct answer if you have one...",
                height=120,
                help="The expected correct answer for comparison.",
            )
        with col2:
            source_document = st.text_area(
                "📄 Source Document / Context (Optional)",
                placeholder="Paste relevant source text or context the AI should have used...",
                height=120,
                help="Source material the AI should have based its response on.",
            )

        st.divider()

        col_submit, col_clear = st.columns([3, 1])
        with col_submit:
            submitted = st.form_submit_button("🚀 Submit for Evaluation", use_container_width=True)

    if submitted:
        # Validation
        errors = []
        if not question.strip():
            errors.append("Question is required.")
        elif len(question.strip()) < 5:
            errors.append("Question is too short (minimum 5 characters).")
        if not ai_response.strip():
            errors.append("AI Response is required.")

        if errors:
            for err in errors:
                st.error(f"❌ {err}")
            return

        # Submit to backend
        payload = {
            "question": question.strip(),
            "ai_response": ai_response.strip(),
            "reference_answer": reference_answer.strip() or None,
            "source_document": source_document.strip() or None,
        }

        with st.spinner("⏳ Submitting evaluation and running analysis..."):
            try:
                resp = httpx.post(
                    f"{API_BASE}/evaluate/sync",
                    json=payload,
                    timeout=120,
                )
                if resp.status_code == 200:
                    result = resp.json()
                    st.success("✅ Evaluation complete!")
                    _display_result(result)
                else:
                    st.error(f"❌ Backend error: {resp.status_code} — {resp.text[:300]}")
            except httpx.ConnectError:
                st.error(
                    "❌ Cannot connect to backend. Please start it with:\n"
                    "```\npython -m uvicorn backend.main:app --reload\n```"
                )
            except Exception as exc:
                st.error(f"❌ Unexpected error: {exc}")

    # Sample inputs
    with st.expander("💡 Load Sample Evaluation (Demo)"):
        st.markdown("Click to auto-fill with a sample hallucination test case:")
        if st.button("Load Sample — Factual Question"):
            st.session_state["sample_loaded"] = True
            st.info(
                "**Question:** What is the capital of Australia?\n\n"
                "**AI Response:** The capital of Australia is Sydney, which is the largest city in the country.\n\n"
                "**Reference:** Canberra is the capital of Australia. Sydney is the largest city but not the capital.\n\n"
                "*(This tests hallucination detection — the AI gave incorrect information.)*"
            )


def _display_result(result: dict):
    """Render the evaluation result in a structured, readable format."""
    st.divider()
    st.subheader("📊 Evaluation Results")

    # Verdict banner
    verdict = result.get("verdict", "UNKNOWN")
    score = result.get("overall_score", 0)
    verdict_color = {"PASS": "🟢", "PARTIAL": "🟡", "FAIL": "🔴", "INSUFFICIENT_EVIDENCE": "⚪"}.get(verdict, "⚪")
    st.markdown(f"### {verdict_color} Verdict: **{verdict}** — Overall Score: **{score:.1f}/10**")

    if result.get("summary"):
        st.info(result["summary"])

    # Dimension scores
    st.subheader("Dimension Breakdown")
    dim_cols = st.columns(4)
    dimensions = ["relevance", "accuracy", "hallucination", "completeness"]
    dim_icons = ["🎯", "✅", "🚨", "📋"]

    for col, dim, icon in zip(dim_cols, dimensions, dim_icons):
        dim_data = result.get(dim)
        with col:
            if dim_data:
                score_val = dim_data.get("score", 0)
                color = "green" if score_val >= 7 else ("orange" if score_val >= 4 else "red")
                st.metric(f"{icon} {dim.capitalize()}", f"{score_val:.1f}/10")
                st.progress(score_val / 10)
                with st.expander("Details"):
                    st.caption(dim_data.get("explanation", "No explanation."))
            else:
                st.metric(f"{icon} {dim.capitalize()}", "N/A")

    # Hallucination level
    hal_level = result.get("hallucination_level")
    if hal_level:
        level_colors = {"none": "🟢", "minor": "🟡", "moderate": "🟠", "severe": "🔴"}
        st.markdown(f"**Hallucination Level:** {level_colors.get(hal_level, '⚪')} {hal_level.upper()}")

    # Evidence
    evidence = result.get("retrieved_evidence", [])
    if evidence:
        with st.expander(f"📚 Retrieved Evidence ({len(evidence)} chunks)"):
            for i, chunk in enumerate(evidence[:5], 1):
                st.markdown(
                    f'<div class="evidence-chunk">'
                    f'<b>#{i} [{chunk.get("dataset","?")}] Score: {chunk.get("score",0):.3f}</b><br>'
                    f'{chunk.get("text","")[:300]}...'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Raw JSON (collapsed)
    with st.expander("🔧 Raw JSON Result"):
        st.json(result)
