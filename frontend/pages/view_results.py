"""View past evaluation results page."""
import streamlit as st
import httpx
from frontend.config import API_BASE


def render():
    st.markdown("""
        <div style="margin-bottom: 1.8rem;">
            <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(139, 92, 246, 0.12); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 9999px; padding: 0.3rem 0.85rem; margin-bottom: 0.8rem;">
                <span style="font-size: 0.8rem;">📊</span>
                <span style="font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #c4b5fd;">
                    Audit History & Telemetry
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0; font-size: 2.4rem;">
                Evaluation <span class="gradient-text-purple">Audit Records</span>
            </h1>
            <p class="subtitle-muted" style="margin-top: 0.5rem; margin-bottom: 1.2rem;">
                Review historical evaluations, inspect dimension score trends, and verify past hallucination detection outcomes stored in SQLite.
            </p>
        </div>
    """, unsafe_allow_html=True)

    try:
        resp = httpx.get(f"{API_BASE}/evaluations", params={"page": 1, "page_size": 50}, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            items = data.get("items", [])
            total = data.get("total", 0)

            # Header stat box
            st.markdown(f"""
                <div style="display: flex; gap: 1rem; margin-bottom: 1.5rem;">
                    <div class="stat-box" style="flex: 1;">
                        <div class="stat-title">Total Audits Stored</div>
                        <div class="stat-val">{total}</div>
                        <div style="font-size: 0.78rem; color: #64748b; margin-top: 0.2rem;">SQLite Async Persistent DB</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            if not items:
                st.info("ℹ️ No evaluations recorded yet. Submit your first test in the **⚡ Submit Evaluation** page.")
                return

            for item in items:
                verdict = item.get("verdict", "PENDING")
                score = item.get("overall_score")
                q = item.get("question", "")[:95]
                ev_id = item.get("evaluation_id", "")[:8]
                status = item.get("status", "")
                hal = item.get("hallucination_level", "none")

                v_pill = {
                    "PASS": '<span class="pill-badge pill-green">PASS</span>',
                    "PARTIAL": '<span class="pill-badge pill-amber">NEEDS IMPROVEMENT</span>',
                    "FAIL": '<span class="pill-badge pill-red">FAIL</span>',
                }.get(verdict, f'<span class="pill-badge">{verdict}</span>')

                display_verdict = "NEEDS IMPROVEMENT" if verdict == "PARTIAL" else verdict
                label = f"[{display_verdict}] {score:.1f}/10 — {q}..." if score is not None else f"[{status.upper()}] {q}..."

                with st.expander(label):
                    c1, c2 = st.columns([1, 2])
                    with c1:
                        st.markdown(f"""
                            <div style="background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); border-radius: 12px; padding: 1rem;">
                                <div style="font-size: 0.8rem; color: #94a3b8; font-weight: 600;">EVALUATION ID</div>
                                <div style="font-family: var(--font-mono); font-size: 0.85rem; color: #cbd5e1; margin-bottom: 0.8rem;">{item.get('evaluation_id', '')}</div>
                                <div style="display: flex; gap: 0.5rem; align-items: center; margin-bottom: 0.5rem;">
                                    {v_pill}
                                    <span style="font-size: 1.2rem; font-weight: 800; color: #ffffff;">{score:.1f} / 10.0</span>
                                </div>
                                <div style="font-size: 0.82rem; color: #94a3b8;">
                                    <b>Hallucination:</b> {hal.upper() if hal else "N/A"}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)
                    with c2:
                        st.markdown(f"""
                            <div style="padding: 0.5rem 0;">
                                <div style="font-size: 0.85rem; font-weight: 700; color: #94a3b8; text-transform: uppercase; margin-bottom: 0.2rem;">Submitted Prompt</div>
                                <div style="color: #f1f5f9; font-size: 0.95rem; margin-bottom: 0.8rem;">"{item.get('question', '')}"</div>
                                <div style="font-size: 0.85rem; font-weight: 700; color: #94a3b8; text-transform: uppercase; margin-bottom: 0.2rem;">Consolidated Verdict Reasoning</div>
                                <div style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.5;">{item.get('consolidated_reasoning') or item.get('summary', 'No summary.')}</div>
                            </div>
                        """, unsafe_allow_html=True)

                    # Per-dimension score breakdown inside audit record
                    dims = ["relevance", "accuracy", "hallucination", "completeness"]
                    d_cols = st.columns(4)
                    for d_col, d_name in zip(d_cols, dims):
                        d_obj = item.get(d_name)
                        with d_col:
                            if d_obj:
                                st.metric(d_name.capitalize(), f"{d_obj.get('score', 0):.1f}/10")
                            else:
                                st.metric(d_name.capitalize(), "N/A")

                    flagged = item.get("flagged_claims") or []
                    if flagged:
                        st.markdown(f"**🚩 Flagged Claims ({len(flagged)}):**")
                        for fc in flagged:
                            st.markdown(f"- `{fc.get('status', 'unsupported').upper()}` — \"{fc.get('claim', '')}\" ({fc.get('reason', '')})")

                    comp = item.get("completeness") or {}
                    missing = comp.get("missing_aspects") or []
                    if missing:
                        st.markdown(f"**⚠️ Missing Aspects ({len(missing)}):**")
                        for m_item in missing:
                            st.markdown(f"- {m_item}")
        else:
            st.error(f"Error fetching evaluations: Status {resp.status_code}")
    except httpx.ConnectError:
        st.error("❌ Backend not reachable on port 8000.")
    except Exception as exc:
        st.error(f"❌ Error: {exc}")
