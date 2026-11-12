"""View past evaluation results page."""
import streamlit as st
import httpx

API_BASE = "http://localhost:8000/api/v1"


def render():
    st.title("📊 Evaluation Results")
    st.markdown("View and analyse all past evaluation submissions.")
    st.divider()

    try:
        resp = httpx.get(f"{API_BASE}/evaluations", params={"page": 1, "page_size": 50}, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            items = data.get("items", [])
            total = data.get("total", 0)

            st.metric("Total Evaluations", total)

            if not items:
                st.info("No evaluations yet. Submit one from the **📝 Submit Evaluation** page.")
                return

            for item in items:
                verdict = item.get("verdict", "PENDING")
                score = item.get("overall_score")
                q = item.get("question", "")[:80]
                ev_id = item.get("evaluation_id", "")[:8]
                status = item.get("status", "")

                v_icon = {"PASS": "🟢", "PARTIAL": "🟡", "FAIL": "🔴"}.get(verdict, "⚪")
                label = f"{v_icon} {verdict} | Score: {score:.1f}/10 | {q}..." if score else f"⏳ {status} | {q}..."

                with st.expander(label):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**ID:** `{item.get('evaluation_id', '')}`")
                        st.write(f"**Status:** {status}")
                        st.write(f"**Verdict:** {verdict}")
                        st.write(f"**Overall Score:** {score}/10" if score else "N/A")
                        hal = item.get("hallucination_level")
                        if hal:
                            st.write(f"**Hallucination:** {hal.upper()}")
                    with col2:
                        st.write(f"**Question:**\n{item.get('question', '')[:200]}")
                        if item.get("summary"):
                            st.caption(item["summary"][:300])
        else:
            st.error(f"Error: {resp.status_code}")
    except httpx.ConnectError:
        st.error("❌ Backend not reachable.")
    except Exception as exc:
        st.error(f"❌ {exc}")
