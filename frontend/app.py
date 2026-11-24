"""
AI Response Validation System — Streamlit Frontend
Multi-page dashboard for the AI evaluation platform (M1.3 - Evaluation Input Module)
"""
import os
import sys
import threading
import time
from pathlib import Path

import httpx
import streamlit as st

# Project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Propagate Streamlit secrets to os.environ for backend services (Gemini API key, etc.)
try:
    for k, v in st.secrets.items():
        if isinstance(v, str) and k not in os.environ:
            os.environ[k] = v
except Exception:
    pass


@st.cache_resource
def ensure_backend_running():
    """Ensure FastAPI backend is running (works automatically in Streamlit Cloud)."""
    try:
        r = httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=1.0)
        if r.status_code == 200:
            return True
    except Exception:
        pass

    def _run_server():
        try:
            import uvicorn
            from backend.main import app as fastapi_app
            uvicorn.run(fastapi_app, host="127.0.0.1", port=8000, log_level="warning")
        except Exception as e:
            print(f"Error starting background backend: {e}")

    server_thread = threading.Thread(target=_run_server, daemon=True)
    server_thread.start()

    # Wait up to 10 seconds for backend to become healthy
    for _ in range(20):
        try:
            r = httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=0.5)
            if r.status_code == 200:
                return True
        except Exception:
            time.sleep(0.5)
    return False


ensure_backend_running()

st.set_page_config(
    page_title="AI Response Validator",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark SaaS theme */
    :root {
        --bg-primary: #0f1117;
        --bg-secondary: #1a1d2e;
        --bg-card: #1e2235;
        --accent-blue: #4f8ef7;
        --accent-purple: #7c5cbf;
        --accent-green: #3ecf8e;
        --accent-red: #e55353;
        --accent-yellow: #f5a623;
        --text-primary: #e8eaf6;
        --text-muted: #8892b0;
    }

    .stApp { background-color: var(--bg-primary); }

    .metric-card {
        background: var(--bg-card);
        border: 1px solid rgba(79,142,247,0.2);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card .value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--accent-blue);
    }
    .metric-card .label {
        color: var(--text-muted);
        font-size: 0.85rem;
        margin-top: 0.3rem;
    }

    .verdict-pass { color: #3ecf8e; font-weight: 700; }
    .verdict-partial { color: #f5a623; font-weight: 700; }
    .verdict-fail { color: #e55353; font-weight: 700; }

    .evidence-chunk {
        background: var(--bg-secondary);
        border-left: 3px solid var(--accent-purple);
        border-radius: 6px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.88rem;
        color: var(--text-primary);
    }

    .score-bar {
        height: 8px;
        border-radius: 4px;
        background: linear-gradient(90deg, #e55353, #f5a623, #3ecf8e);
        margin: 4px 0;
    }

    h1, h2, h3 { color: var(--text-primary) !important; }

    .stButton > button {
        background: linear-gradient(135deg, var(--accent-blue), var(--accent-purple));
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 AI Validator")
    st.markdown("**Response Validation & Hallucination Detection**")
    st.divider()

    page = st.radio(
        "Navigate",
        [
            "🏠 Dashboard",
            "📝 Submit Evaluation",
            "📊 View Results",
            "📚 Knowledge Base",
            "⚙️ Settings",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("Milestone 1 — Foundation Build")
    st.caption("Infosys Springboard Internship")

# ── Import and dispatch pages ─────────────────────────────────
if page == "🏠 Dashboard":
    from frontend.pages.dashboard import render
    render()
elif page == "📝 Submit Evaluation":
    from frontend.pages.submit_evaluation import render
    render()
elif page == "📊 View Results":
    from frontend.pages.view_results import render
    render()
elif page == "📚 Knowledge Base":
    from frontend.pages.knowledge_base import render
    render()
elif page == "⚙️ Settings":
    from frontend.pages.settings import render
    render()
