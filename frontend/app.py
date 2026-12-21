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

st.set_page_config(
    page_title="Spectra — AI Response Validator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Propagate Streamlit secrets to os.environ for backend services (Gemini API key, etc.)
try:
    for k, v in st.secrets.items():
        if isinstance(v, str) and k not in os.environ:
            os.environ[k] = v
except Exception:
    pass


_backend_error: str | None = None


def ensure_backend_running():
    """Ensure FastAPI backend is running (works automatically in Streamlit Cloud)."""
    global _backend_error
    try:
        r = httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=1.0)
        if r.status_code == 200:
            return True
    except Exception:
        pass

    if not getattr(ensure_backend_running, "_started", False):
        ensure_backend_running._started = True

        def _run_server():
            global _backend_error
            try:
                import asyncio
                import uvicorn
                from backend.config import get_settings
                from backend.main import app as fastapi_app

                get_settings.cache_clear()
                config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=8000, log_level="warning")
                server = uvicorn.Server(config)
                server.install_signal_handlers = lambda: None
                asyncio.run(server.serve())
            except Exception as e:
                _backend_error = str(e)
                print(f"Error starting background backend: {e}")

        server_thread = threading.Thread(target=_run_server, daemon=True)
        server_thread.start()

    # Brief 2s wait so Streamlit /healthz responds immediately (in-process fallback handles calls if still warming)
    for _ in range(4):
        try:
            r = httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=0.5)
            if r.status_code == 200:
                return True
        except Exception:
            time.sleep(0.5)
    return False


if not ensure_backend_running() and _backend_error:
    st.warning(f"Backend startup error: {_backend_error}")

# ── Dynamic Glassmorphic Dark-Ambient Theme ────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --font-main: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        --font-mono: 'JetBrains Mono', monospace;
        
        /* Dark Ambient Palette matching the reference blur artwork */
        --bg-void: #06070a;
        --bg-card: rgba(15, 17, 26, 0.65);
        --bg-card-hover: rgba(22, 26, 40, 0.85);
        --glass-border: rgba(255, 255, 255, 0.08);
        --glass-border-hover: rgba(168, 85, 247, 0.45);
        
        /* Ambient Glow Accents */
        --glow-violet: rgba(139, 92, 246, 0.25);
        --glow-amber: rgba(217, 119, 6, 0.22);
        --glow-cyan: rgba(56, 189, 248, 0.2);
        
        /* Accent Colors */
        --primary-indigo: #6366f1;
        --primary-purple: #8b5cf6;
        --accent-amber: #f59e0b;
        --accent-emerald: #10b981;
        --accent-rose: #f43f5e;
        
        --text-primary: #f8fafc;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
    }

    * {
        font-family: var(--font-main);
    }

    /* ── Main App Ambient Mesh Background ──────────────────────── */
    .stApp {
        background-color: var(--bg-void);
        background-image: 
            radial-gradient(circle at 85% 12%, rgba(139, 92, 246, 0.18) 0%, transparent 45%),
            radial-gradient(circle at 78% 48%, rgba(217, 119, 6, 0.14) 0%, transparent 42%),
            radial-gradient(circle at 15% 85%, rgba(99, 102, 241, 0.10) 0%, transparent 40%),
            radial-gradient(circle at 50% 50%, rgba(15, 18, 28, 0.8) 0%, var(--bg-void) 100%);
        background-attachment: fixed;
        color: var(--text-primary);
    }

    /* ── Sleek Sidebar ─────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: rgba(10, 12, 18, 0.75) !important;
        backdrop-filter: blur(24px) !important;
        -webkit-backdrop-filter: blur(24px) !important;
        border-right: 1px solid var(--glass-border) !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: var(--glass-border) !important;
        margin: 1.2rem 0 !important;
    }

    /* Radio navigation buttons styling */
    [data-testid="stSidebar"] .stRadio > div {
        gap: 0.4rem;
    }

    [data-testid="stSidebar"] .stRadio label {
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid transparent;
        border-radius: 12px;
        padding: 0.65rem 1rem !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
        cursor: pointer;
    }

    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(139, 92, 246, 0.08);
        border-color: rgba(139, 92, 246, 0.25);
        transform: translateX(4px);
    }

    /* ── Glass Cards & Containers ──────────────────────────────── */
    .glass-card {
        background: var(--bg-card);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.5);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        margin-bottom: 1.2rem;
    }

    .glass-card:hover {
        border-color: var(--glass-border-hover);
        box-shadow: 0 16px 40px -10px rgba(139, 92, 246, 0.15);
        transform: translateY(-2px);
    }

    /* ── Gradient Headings ─────────────────────────────────────── */
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 45%, #94a3b8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }

    .gradient-text-purple {
        background: linear-gradient(135deg, #c084fc 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .gradient-text-amber {
        background: linear-gradient(135deg, #fbbf24 0%, #f97316 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .subtitle-muted {
        color: var(--text-secondary);
        font-size: 1.05rem;
        font-weight: 400;
        line-height: 1.6;
        margin-bottom: 1.5rem;
    }

    /* ── Stat Metric Badges ────────────────────────────────────── */
    .stat-box {
        background: rgba(18, 21, 33, 0.6);
        border: 1px solid var(--glass-border);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
    }

    .stat-box:hover {
        border-color: rgba(255, 255, 255, 0.15);
        transform: translateY(-2px);
    }

    .stat-box .stat-glow {
        position: absolute;
        width: 60px;
        height: 60px;
        border-radius: 50%;
        top: -15px;
        right: -15px;
        filter: blur(25px);
        opacity: 0.5;
    }

    .stat-title {
        color: var(--text-muted);
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.3rem;
    }

    .stat-val {
        font-size: 1.85rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.02em;
    }

    /* ── High-Tech Buttons ─────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #c026d3 100%) !important;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 12px !important;
        padding: 0.65rem 1.8rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.01em !important;
        box-shadow: 0 4px 20px rgba(124, 58, 237, 0.35) !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 28px rgba(124, 58, 237, 0.55) !important;
        border-color: rgba(255, 255, 255, 0.4) !important;
    }

    .stButton > button:active {
        transform: translateY(0px) !important;
    }

    /* ── Form Inputs & Text Areas ──────────────────────────────── */
    .stTextArea textarea, .stTextInput input {
        background: rgba(13, 16, 26, 0.75) !important;
        color: #f1f5f9 !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 12px !important;
        font-size: 0.95rem !important;
        padding: 0.85rem 1rem !important;
        backdrop-filter: blur(10px) !important;
        transition: all 0.25s ease !important;
    }

    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: rgba(139, 92, 246, 0.65) !important;
        box-shadow: 0 0 20px rgba(139, 92, 246, 0.25) !important;
        background: rgba(18, 22, 36, 0.9) !important;
    }

    /* ── Progress & Score Bars ─────────────────────────────────── */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899) !important;
        border-radius: 9999px !important;
    }

    .stProgress > div > div > div {
        background: rgba(255, 255, 255, 0.06) !important;
        border-radius: 9999px !important;
        height: 8px !important;
    }

    /* ── Expanders ─────────────────────────────────────────────── */
    [data-testid="stExpander"] {
        background: rgba(15, 18, 28, 0.5) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: 14px !important;
        backdrop-filter: blur(16px) !important;
        overflow: hidden !important;
        margin-bottom: 0.8rem !important;
    }

    [data-testid="stExpander"] summary {
        font-weight: 600 !important;
        color: var(--text-primary) !important;
        padding: 0.8rem 1.2rem !important;
    }

    /* ── Pill Tags ─────────────────────────────────────────────── */
    .pill-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.3rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    .pill-purple {
        background: rgba(139, 92, 246, 0.15);
        color: #c4b5fd;
        border: 1px solid rgba(139, 92, 246, 0.35);
    }

    .pill-green {
        background: rgba(16, 185, 129, 0.15);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .pill-amber {
        background: rgba(245, 158, 11, 0.15);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }

    .pill-red {
        background: rgba(244, 63, 94, 0.15);
        color: #fda4af;
        border: 1px solid rgba(244, 63, 94, 0.35);
    }

    /* ── Custom Scrollbar ──────────────────────────────────────── */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: var(--bg-void);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.15);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(139, 92, 246, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar Navigation ────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style="padding: 0.5rem 0.2rem 1.2rem 0.2rem;">
            <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.2rem;">
                <span style="font-size: 1.8rem;">⚡</span>
                <span style="font-size: 1.35rem; font-weight: 800; letter-spacing: -0.02em; color: #ffffff;">Spectra</span>
            </div>
            <p style="color: #94a3b8; font-size: 0.85rem; margin: 0; font-weight: 500;">
                AI Response & Hallucination Auditor
            </p>
        </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "🏠 Overview Dashboard",
            "⚡ Submit Evaluation",
            "📦 Batch Evaluation",
            "📈 Scoring Dashboard",
            "📊 Past Audit Logs",
            "📚 Knowledge Base (RAG)",
            "⚙️ System Settings",
        ],
        label_visibility="collapsed",
    )

    st.markdown("""
        <div style="margin-top: 3.5rem; padding: 1.2rem; background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.06); border-radius: 14px;">
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.4rem;">
                <span style="width: 8px; height: 8px; border-radius: 50%; background: #10b981; display: inline-block; box-shadow: 0 0 8px #10b981;"></span>
                <span style="font-size: 0.82rem; font-weight: 600; color: #e2e8f0;">Engine Active</span>
            </div>
            <div style="font-size: 0.76rem; color: #64748b; line-height: 1.4;">
                Multi-Agent Audit Pipeline<br>
                RAG + LLM-as-a-Judge
            </div>
        </div>
    """, unsafe_allow_html=True)

# ── Page Dispatcher ───────────────────────────────────────────
if page == "🏠 Overview Dashboard":
    from frontend.pages.dashboard import render
    render()
elif page == "⚡ Submit Evaluation":
    from frontend.pages.submit_evaluation import render
    render()
elif page == "📦 Batch Evaluation":
    from frontend.pages.batch_evaluation import render
    render()
elif page == "📈 Scoring Dashboard":
    from frontend.pages.scoring_dashboard import render
    render()
elif page == "📊 Past Audit Logs":
    from frontend.pages.view_results import render
    render()
elif page == "📚 Knowledge Base (RAG)":
    from frontend.pages.knowledge_base import render
    render()
elif page == "⚙️ System Settings":
    from frontend.pages.settings import render
    render()
