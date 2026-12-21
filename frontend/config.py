"""
Frontend Configuration
======================
Reads API base URL from Streamlit secrets (when deployed to Streamlit Cloud)
or falls back to environment variable / localhost for local development.
"""
import os

def _get_api_base() -> str:
    # 1. Try Streamlit secrets (Streamlit Cloud deployment)
    try:
        import streamlit as st
        url = st.secrets.get("BACKEND_URL", "")
        if url:
            return url.rstrip("/")
    except Exception:
        pass

    # 2. Try environment variable
    url = os.environ.get("BACKEND_URL", "")
    if url:
        return url.rstrip("/")

    # 3. Local / embedded backend fallback (127.0.0.1 avoids IPv6 ::1 mismatch on Linux)
    return "http://127.0.0.1:8000/api/v1"

API_BASE = _get_api_base()
