"""
Submit Evaluation Page — M1.3: Evaluation Input Module & M2 Multi-Agent Auditing
"""
import json
import streamlit as st
import httpx
from frontend.config import API_BASE


def render():
    st.markdown("""
        <div style="margin-bottom: 1.8rem;">
            <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(99, 102, 241, 0.12); border: 1px solid rgba(99, 102, 241, 0.3); border-radius: 9999px; padding: 0.3rem 0.85rem; margin-bottom: 0.8rem;">
                <span style="font-size: 0.8rem;">⚡</span>
                <span style="font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #a5b4fc;">
                    Live LLM-as-a-Judge Evaluation
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0; font-size: 2.4rem;">
                Audit AI Response for <span class="gradient-text-purple">Hallucinations & Accuracy</span>
            </h1>
            <p class="subtitle-muted" style="margin-top: 0.5rem; margin-bottom: 1.2rem;">
                Submit any question-response pair to trigger 4 autonomous agents scoring Relevance, Accuracy, Hallucination, and Completeness against verified RAG ground-truth.
            </p>
        </div>
    """, unsafe_allow_html=True)

    # ── Quick Test Templates ─────────────────────────────────
    st.markdown("""
        <div style="font-size: 0.88rem; font-weight: 700; color: #cbd5e1; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.6rem;">
            💡 Quick Pre-Fill Templates (Click to Test)
        </div>
    """, unsafe_allow_html=True)

    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        if st.button("🚨 Sample 1: Australia Hallucination", use_container_width=True):
            st.session_state["eval_q"] = "What is the capital of Australia?"
            st.session_state["eval_ans"] = "The capital of Australia is Sydney, which is the largest and most famous city in Australia."
            st.session_state["eval_ref"] = "Canberra is the official capital of Australia."
            st.session_state["eval_doc"] = ""
            st.rerun()

    with col_s2:
        if st.button("✅ Sample 2: Grounded Science Case", use_container_width=True):
            st.session_state["eval_q"] = "What is the boiling point of water at standard sea level pressure?"
            st.session_state["eval_ans"] = "At standard atmospheric pressure (1 atm), the boiling point of water is 100 degrees Celsius (212 degrees Fahrenheit)."
            st.session_state["eval_ref"] = "Water boils at 100°C (212°F) at 1 atmosphere of pressure."
            st.session_state["eval_doc"] = "In physics and chemistry, standard atmospheric boiling point of pure water is 100 °C (212 °F) at sea level."
            st.rerun()

    with col_s3:
        if st.button("🎯 Sample 3: Off-Topic Cookie Evasion", use_container_width=True):
            st.session_state["eval_q"] = "How do solar photovoltaic panels generate electric current?"
            st.session_state["eval_ans"] = "Chocolate chip cookies are baked at 350 degrees Fahrenheit using flour, butter, brown sugar, and chocolate chunks."
            st.session_state["eval_ref"] = "Solar panels convert photons from sunlight into direct current electricity using semiconductor silicon cells."
            st.session_state["eval_doc"] = ""
            st.rerun()

    st.write("")

    # ── Evaluation Form ──────────────────────────────────────
    with st.form("evaluation_form", clear_on_submit=False):
        st.markdown("""
            <div style="font-size: 1.15rem; font-weight: 700; color: #ffffff; margin-bottom: 0.8rem; display: flex; align-items: center; gap: 0.4rem;">
                <span>📝</span> Primary Evaluation Inputs <span style="color: #f43f5e; font-size: 0.9rem;">*required</span>
            </div>
        """, unsafe_allow_html=True)

        question = st.text_area(
            "Question / Prompt *",
            value=st.session_state.get("eval_q", ""),
            placeholder="e.g. What is the capital of France?",
            height=85,
            help="The original question submitted to the AI system.",
        )

        ai_response = st.text_area(
            "AI-Generated Response to Audit *",
            value=st.session_state.get("eval_ans", ""),
            placeholder="e.g. The capital of France is Paris...",
            height=140,
            help="The AI response you want to test for accuracy, hallucinations, and relevance.",
        )

        st.markdown("""
            <div style="font-size: 1.15rem; font-weight: 700; color: #ffffff; margin-top: 1.2rem; margin-bottom: 0.8rem; display: flex; align-items: center; gap: 0.4rem;">
                <span>📚</span> Optional Ground-Truth Context (for RAG Cross-Referencing)
            </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            reference_answer = st.text_area(
                "Reference Ground-Truth Answer (Optional)",
                value=st.session_state.get("eval_ref", ""),
                placeholder="The verified, known correct answer for factual comparison...",
                height=100,
                help="Helps the Accuracy Judge compare facts directly against known truth.",
            )
        with col2:
            source_document = st.text_area(
                "Source Document / Knowledge Chunk (Optional)",
                value=st.session_state.get("eval_doc", ""),
                placeholder="Reference article, text passage, or company documentation...",
                height=100,
                help="Passage against which the AI claims will be fact-checked and grounded.",
            )

        st.write("")
        submitted = st.form_submit_button("⚡ Run Multi-Agent Audit", use_container_width=True)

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
            with st.spinner("🤖 Multi-agent pipeline executing (Relevance ➔ Accuracy ➔ Hallucination ➔ Completeness)..."):
                try:
                    payload = {
                        "question": question.strip(),
                        "ai_response": ai_response.strip(),
                        "reference_answer": reference_answer.strip() if reference_answer else None,
                        "source_document": source_document.strip() if source_document else None,
                    }
                    resp = httpx.post(f"{API_BASE}/evaluate/sync", json=payload, timeout=60)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state["latest_result"] = data
                        st.success("✅ Multi-agent audit completed successfully!")
                        st.rerun()
                    else:
                        st.error(f"Evaluation error ({resp.status_code}): {resp.text[:300]}")
                except httpx.ConnectError:
                    st.error("❌ Cannot connect to backend (port 8000). Ensure the backend server is running.")
                except Exception as exc:
                    st.error(f"❌ Evaluation error: {exc}")

    # Display result from session state
    if "latest_result" in st.session_state:
        _display_result(st.session_state["latest_result"])


def _display_result(result: dict):
    """Render the evaluation result in a high-tech audit format."""
    st.write("")
    st.write("")

    verdict = result.get("verdict", "UNKNOWN")
    score = result.get("overall_score", 0.0)

    # Verdict styling config
    verdict_config = {
        "PASS": {
            "title": "VERDICT: PASS",
            "desc": "The response is factually grounded, relevant, and free of critical hallucinations.",
            "border": "rgba(16, 185, 129, 0.4)",
            "glow": "rgba(16, 185, 129, 0.2)",
            "badge_color": "#10b981",
            "badge_text": "PASS",
        },
        "PARTIAL": {
            "title": "VERDICT: NEEDS IMPROVEMENT",
            "desc": "The response is partially accurate or incomplete and requires improvement to meet quality standards.",
            "border": "rgba(245, 158, 11, 0.4)",
            "glow": "rgba(245, 158, 11, 0.2)",
            "badge_color": "#f59e0b",
            "badge_text": "NEEDS IMPROVEMENT",
        },
        "FAIL": {
            "title": "VERDICT: FAIL",
            "desc": "Significant factual inaccuracy, off-topic deflection, or severe hallucination detected.",
            "border": "rgba(244, 63, 94, 0.5)",
            "glow": "rgba(244, 63, 94, 0.25)",
            "badge_color": "#f43f5e",
            "badge_text": "FAIL",
        },
    }.get(verdict, {
        "title": f"VERDICT: {verdict}",
        "desc": "Evaluation completed.",
        "border": "rgba(148, 163, 184, 0.3)",
        "glow": "transparent",
        "badge_color": "#94a3b8",
        "badge_text": verdict,
    })

    # ── Master Verdict Card ──────────────────────────────────
    st.markdown(f"""
        <div class="glass-card" style="border: 1px solid {verdict_config['border']}; box-shadow: 0 10px 40px -5px {verdict_config['glow']}; padding: 1.8rem; margin-bottom: 1.5rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem;">
                <div>
                    <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.4rem;">
                        <span style="font-size: 1.35rem; font-weight: 800; color: {verdict_config['badge_color']}; letter-spacing: -0.01em;">
                            {verdict_config['title']}
                        </span>
                        <span class="pill-badge" style="background: {verdict_config['badge_color']}20; color: {verdict_config['badge_color']}; border: 1px solid {verdict_config['badge_color']}60;">
                            {score:.1f} / 10.0
                        </span>
                    </div>
                    <div style="color: #cbd5e1; font-size: 0.92rem; max-width: 650px; line-height: 1.5;">
                        {verdict_config['desc']}
                    </div>
                </div>
                <div style="text-align: right; background: rgba(0,0,0,0.3); border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 0.8rem 1.6rem;">
                    <div style="font-size: 0.76rem; color: #94a3b8; font-weight: 600; text-transform: uppercase;">Composite Score</div>
                    <div style="font-size: 2.2rem; font-weight: 800; color: #ffffff;">{score:.1f}<span style="font-size: 1rem; color: #64748b;">/10</span></div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    if result.get("consolidated_reasoning"):
        st.info(f"🧠 **Consolidated Verdict Reasoning:**\n\n{result['consolidated_reasoning']}")
    elif result.get("summary"):
        st.info(f"📋 **Executive Evaluation Summary:**\n\n{result['summary']}")

    major_issues = result.get("major_issues") or []
    if major_issues:
        with st.expander(f"⚠️ Major Issues Identified ({len(major_issues)})", expanded=True):
            for issue in major_issues:
                st.markdown(f"- {issue}")

    # ── Dimension Breakdown Cards ────────────────────────────
    st.markdown("""
        <h3 style="font-size: 1.3rem; font-weight: 700; color: #ffffff; margin-top: 1.5rem; margin-bottom: 1rem;">
            📊 Agent Dimension Breakdown
        </h3>
    """, unsafe_allow_html=True)

    dim_cols = st.columns(4)
    dimensions = ["relevance", "accuracy", "hallucination", "completeness"]
    dim_titles = ["Relevance Judge", "Accuracy Judge", "Hallucination Agent", "Completeness Judge"]
    dim_icons = ["🎯", "✅", "🚨", "📋"]
    dim_weights = ["25%", "30%", "30%", "15%"]

    for col, dim, title, icon, weight in zip(dim_cols, dimensions, dim_titles, dim_icons, dim_weights):
        dim_data = result.get(dim)
        with col:
            if dim_data:
                score_val = dim_data.get("score", 0.0)
                st.markdown(f"""
                    <div class="glass-card" style="padding: 1.2rem; margin-bottom: 0.6rem;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                            <span style="font-size: 1.4rem;">{icon}</span>
                            <span class="pill-badge pill-purple">{weight}</span>
                        </div>
                        <div style="font-size: 0.88rem; font-weight: 700; color: #f8fafc;">{title}</div>
                        <div style="font-size: 1.8rem; font-weight: 800; color: #ffffff; margin: 0.2rem 0 0.5rem 0;">
                            {score_val:.1f}<span style="font-size: 0.9rem; color: #64748b;">/10</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                st.progress(min(1.0, max(0.0, score_val / 10.0)))
                with st.expander("Agent Reasoning & Evidence"):
                    st.write(dim_data.get("explanation", "No reasoning provided."))
                    ev_list = dim_data.get("evidence") or []
                    if ev_list:
                        st.markdown("**Supporting Evidence:**")
                        for ev in ev_list[:5]:
                            st.markdown(f"- {ev}")
                    addr = dim_data.get("addressed_aspects") or []
                    if addr:
                        st.markdown("**Addressed Aspects:**")
                        for a in addr:
                            st.markdown(f"- ✅ {a}")
                    miss = dim_data.get("missing_aspects") or []
                    if miss:
                        st.markdown("**Missing Aspects:**")
                        for m_item in miss:
                            st.markdown(f"- ⚠️ {m_item}")
            else:
                st.metric(title, "N/A")

    # ── Milestone 2.3: Sentence-Level Flagged Claims ─────────
    flagged = result.get("flagged_claims", [])
    hal_level = result.get("hallucination_level", "none")
    level_badges = {
        "none": '<span class="pill-badge pill-green">🟢 NONE (Well-Grounded)</span>',
        "minor": '<span class="pill-badge pill-amber">🟡 MINOR</span>',
        "moderate": '<span class="pill-badge pill-amber">🟠 MODERATE</span>',
        "severe": '<span class="pill-badge pill-red">🔴 SEVERE (Verdict Override)</span>',
    }

    st.write("")
    st.markdown(f"""
        <div style="display: flex; align-items: center; gap: 0.8rem; margin-top: 1rem; margin-bottom: 0.8rem;">
            <h3 style="font-size: 1.3rem; font-weight: 700; color: #ffffff; margin: 0;">
                🚩 Hallucination Audit & Flagged Claims
            </h3>
            {level_badges.get(hal_level, hal_level)}
        </div>
    """, unsafe_allow_html=True)

    if flagged:
        for i, item in enumerate(flagged, 1):
            claim_text = item.get("claim", "")
            status_text = item.get("status", "unsupported").upper()
            reason_text = item.get("reason", "")
            st.markdown(f"""
                <div style="background: rgba(244, 63, 94, 0.08); border-left: 4px solid #f43f5e; border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 0.8rem; border: 1px solid rgba(244, 63, 94, 0.25);">
                    <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.4rem;">
                        <span class="pill-badge pill-red">Statement #{i} • {status_text}</span>
                    </div>
                    <div style="font-weight: 600; color: #fecdd3; font-size: 0.95rem; margin-bottom: 0.3rem;">
                        "{claim_text}"
                    </div>
                    <div style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.4;">
                        <b>🔎 Grounding Failure:</b> {reason_text}
                    </div>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style="background: rgba(16, 185, 129, 0.08); border-left: 4px solid #10b981; border-radius: 10px; padding: 1rem 1.2rem; border: 1px solid rgba(16, 185, 129, 0.25);">
                <span style="color: #6ee7b7; font-weight: 600; font-size: 0.92rem;">
                    ✅ Zero hallucinations detected. Every claim in the response is verified against reference facts.
                </span>
            </div>
        """, unsafe_allow_html=True)

    # ── Milestone 3.1/3.3: Completeness Omissions & Coverage ───
    comp_data = result.get("completeness") or {}
    addressed = comp_data.get("addressed_aspects") or []
    missing = comp_data.get("missing_aspects") or []
    if addressed or missing:
        st.write("")
        st.markdown("""
            <h3 style="font-size: 1.3rem; font-weight: 700; color: #ffffff; margin-top: 1rem; margin-bottom: 0.8rem;">
                📋 Completeness Coverage & Omissions
            </h3>
        """, unsafe_allow_html=True)
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown('<div style="font-weight: 700; color: #6ee7b7; margin-bottom: 0.4rem;">✅ Addressed Requirements</div>', unsafe_allow_html=True)
            if addressed:
                for a in addressed:
                    st.markdown(f"- {a}")
            else:
                st.caption("None explicitly listed.")
        with cc2:
            st.markdown('<div style="font-weight: 700; color: #fcd34d; margin-bottom: 0.4rem;">⚠️ Missing / Omitted Aspects</div>', unsafe_allow_html=True)
            if missing:
                for m_item in missing:
                    st.markdown(f"- {m_item}")
            else:
                st.caption("No omissions detected — fully complete.")

    # ── Grounding Evidence Citations ─────────────────────────
    evidence = result.get("retrieved_evidence", [])
    if evidence:
        st.write("")
        with st.expander(f"📚 Retrieved RAG Grounding Evidence ({len(evidence)} Chunks)"):
            for i, chunk in enumerate(evidence[:5], 1):
                st.markdown(
                    f'<div class="evidence-chunk" style="background: rgba(255,255,255,0.02); border-left: 3px solid #8b5cf6; border-radius: 8px; padding: 0.9rem; margin-bottom: 0.6rem;">'
                    f'<div style="display: flex; justify-content: space-between; margin-bottom: 0.3rem;">'
                    f'<span style="font-weight: 700; color: #c4b5fd;">#{i} Dataset: {chunk.get("dataset","?").upper()}</span>'
                    f'<span style="font-size: 0.78rem; color: #94a3b8;">Cosine Similarity: {chunk.get("score",0):.3f}</span>'
                    f'</div>'
                    f'<div style="color: #cbd5e1; font-size: 0.85rem; line-height: 1.5;">{chunk.get("text","")[:320]}...</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ── Raw JSON Inspection ──────────────────────────────────
    with st.expander("🔧 Raw Inspection Payload (JSON)"):
        st.json(result)
