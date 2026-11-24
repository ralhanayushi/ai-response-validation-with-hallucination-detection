"""
Submit Evaluation Page — M1.3: Evaluation Input Module
Single interface for submitting question + AI response + optional reference.
"""
import json
import streamlit as st
import httpx
from frontend.config import API_BASE


def render():
    st.title("📝 Submit Evaluation")
    st.markdown("Evaluate an AI-generated response for **Relevance, Accuracy, Hallucination, and Completeness**.")
    st.divider()

    # Pre-fill sample helper buttons
    st.markdown("##### 💡 Quick Test Templates (Click to Auto-Fill)")
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        if st.button("🧪 Sample 1: Hallucination Case", use_container_width=True):
            st.session_state["eval_q"] = "What is the capital of Australia?"
            st.session_state["eval_ans"] = "The capital of Australia is Sydney, which is the largest and most famous city in Australia."
            st.session_state["eval_ref"] = "Canberra is the official capital of Australia."
            st.session_state["eval_doc"] = ""
            st.rerun()

    with col_s2:
        if st.button("🧪 Sample 2: Accurate Case", use_container_width=True):
            st.session_state["eval_q"] = "What is the boiling point of water at standard sea level pressure?"
            st.session_state["eval_ans"] = "At standard atmospheric pressure (1 atm), the boiling point of water is 100 degrees Celsius (212 degrees Fahrenheit)."
            st.session_state["eval_ref"] = "Water boils at 100°C (212°F) at 1 atmosphere of pressure."
            st.session_state["eval_doc"] = "In physics and chemistry, standard atmospheric boiling point of pure water is 100 °C (212 °F) at sea level."
            st.rerun()

    with col_s3:
        if st.button("🧪 Sample 3: Off-Topic Case", use_container_width=True):
            st.session_state["eval_q"] = "What causes ocean tides?"
            st.session_state["eval_ans"] = "Python is a popular programming language created by Guido van Rossum in 1991."
            st.session_state["eval_ref"] = "Ocean tides are caused primarily by the gravitational pull of the Moon and Sun on the Earth."
            st.session_state["eval_doc"] = ""
            st.rerun()

    st.write("")

    # Form
    with st.form("evaluation_form", clear_on_submit=False):
        st.subheader("1. Required Inputs")

        question = st.text_area(
            "🔹 Question *",
            value=st.session_state.get("eval_q", ""),
            placeholder="e.g. What is the capital of Australia?",
            height=90,
            help="The original prompt or question posed to the AI.",
        )

        ai_response = st.text_area(
            "🔹 AI-Generated Response *",
            value=st.session_state.get("eval_ans", ""),
            placeholder="e.g. The capital of Australia is Sydney...",
            height=160,
            help="The AI response you want to test for accuracy and hallucinations.",
        )

        st.subheader("2. Optional Grounding Inputs")
        col1, col2 = st.columns(2)
        with col1:
            reference_answer = st.text_area(
                "📌 Reference / Ground-Truth Answer (Optional)",
                value=st.session_state.get("eval_ref", ""),
                placeholder="The known correct answer for verification...",
                height=110,
                help="Helps the Accuracy Judge compare facts directly.",
            )
        with col2:
            source_document = st.text_area(
                "📄 Source Document / Context (Optional)",
                value=st.session_state.get("eval_doc", ""),
                placeholder="Reference article, text, or documentation...",
                height=110,
                help="Passage against which the AI claims will be fact-checked.",
            )

        st.divider()
        submitted = st.form_submit_button("🚀 Submit for Evaluation", use_container_width=True)

    if submitted:
        errors = []
        if not question or not question.strip():
            errors.append("Question is required.")
        elif len(question.strip()) < 5:
            errors.append("Question must be at least 5 characters.")

        if not ai_response or not ai_response.strip():
            errors.append("AI-Generated Response is required (paste the answer to evaluate).")

        if errors:
            for err in errors:
                st.error(f"⚠️ {err}")
        else:
            payload = {
                "question": question.strip(),
                "ai_response": ai_response.strip(),
                "reference_answer": reference_answer.strip() or None,
                "source_document": source_document.strip() or None,
            }

            with st.spinner("⏳ Analyzing response with 4 Judge Agents (Relevance, Accuracy, Hallucination, Completeness)..."):
                try:
                    resp = httpx.post(
                        f"{API_BASE}/evaluate/sync",
                        json=payload,
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        st.session_state["latest_result"] = resp.json()
                        st.success("✅ Evaluation complete!")
                    else:
                        st.error(f"❌ Backend error {resp.status_code}: {resp.text[:300]}")
                except httpx.ConnectError:
                    st.error("❌ Cannot connect to backend (port 8000). Ensure the backend server is running.")
                except Exception as exc:
                    st.error(f"❌ Evaluation error: {exc}")

    # Display result from session state
    if "latest_result" in st.session_state:
        _display_result(st.session_state["latest_result"])


def _display_result(result: dict):
    """Render the evaluation result in a structured, readable format."""
    st.divider()
    st.subheader("📊 Evaluation Results")

    # Verdict banner
    verdict = result.get("verdict", "UNKNOWN")
    score = result.get("overall_score", 0.0)
    verdict_badge = {
        "PASS": "🟢 PASS",
        "PARTIAL": "🟡 PARTIAL",
        "FAIL": "🔴 FAIL",
        "INSUFFICIENT_EVIDENCE": "⚪ INSUFFICIENT EVIDENCE",
    }.get(verdict, f"⚪ {verdict}")

    col_v1, col_v2 = st.columns([2, 1])
    with col_v1:
        st.markdown(f"### Final Verdict: **{verdict_badge}**")
        if result.get("summary"):
            st.info(result["summary"])
    with col_v2:
        st.metric("Overall Score", f"{score:.1f} / 10.0")

    # Dimension scores
    st.write("---")
    st.subheader("Agent Dimension Breakdown")
    dim_cols = st.columns(4)
    dimensions = ["relevance", "accuracy", "hallucination", "completeness"]
    dim_icons = ["🎯", "✅", "🚨", "📋"]

    for col, dim, icon in zip(dim_cols, dimensions, dim_icons):
        dim_data = result.get(dim)
        with col:
            if dim_data:
                score_val = dim_data.get("score", 0.0)
                st.metric(f"{icon} {dim.capitalize()}", f"{score_val:.1f}/10")
                st.progress(min(1.0, max(0.0, score_val / 10.0)))
                with st.expander("Explanation"):
                    st.write(dim_data.get("explanation", "No explanation."))
            else:
                st.metric(f"{icon} {dim.capitalize()}", "N/A")

    # Hallucination level & Flagged Claims (Milestone 2.3)
    hal_level = result.get("hallucination_level")
    if hal_level:
        level_icons = {"none": "🟢 None (Well-Grounded)", "minor": "🟡 Minor Hallucinations", "moderate": "🟠 Moderate Hallucinations", "severe": "🔴 Severe Hallucinations"}
        st.markdown(f"**Detected Hallucination Level:** {level_icons.get(hal_level, hal_level.upper())}")

    flagged = result.get("flagged_claims", [])
    if flagged:
        st.subheader("🚩 Specific Flagged Hallucinated / Unsupported Claims")
        for i, item in enumerate(flagged, 1):
            claim_text = item.get("claim", "")
            status_text = item.get("status", "unsupported").upper()
            reason_text = item.get("reason", "")
            st.warning(
                f"**Claim #{i} [{status_text}]:** \"{claim_text}\"\n\n"
                f"🔎 *Reason:* {reason_text}"
            )

    # Evidence
    evidence = result.get("retrieved_evidence", [])
    if evidence:
        with st.expander(f"📚 Retrieved Grounding Evidence ({len(evidence)} chunks)"):
            for i, chunk in enumerate(evidence[:5], 1):
                st.markdown(
                    f'<div class="evidence-chunk">'
                    f'<b>#{i} [{chunk.get("dataset","?")}] Similarity: {chunk.get("score",0):.3f}</b><br>'
                    f'{chunk.get("text","")[:300]}...'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Raw JSON
    with st.expander("🔧 Raw JSON Data"):
        st.json(result)
