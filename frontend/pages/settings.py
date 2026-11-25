"""Settings page."""
import streamlit as st


def render():
    st.markdown("""
        <div style="margin-bottom: 1.8rem;">
            <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(148, 163, 184, 0.12); border: 1px solid rgba(148, 163, 184, 0.3); border-radius: 9999px; padding: 0.3rem 0.85rem; margin-bottom: 0.8rem;">
                <span style="font-size: 0.8rem;">⚙️</span>
                <span style="font-size: 0.76rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #cbd5e1;">
                    System Configuration
                </span>
            </div>
            <h1 class="hero-title" style="margin: 0; font-size: 2.4rem;">
                Platform <span class="gradient-text-purple">Settings & Telemetry</span>
            </h1>
            <p class="subtitle-muted" style="margin-top: 0.5rem; margin-bottom: 1.2rem;">
                Configure Google GenAI credentials, embedding dimensions, vector store paths, and CLI operational shortcuts.
            </p>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
            <div class="glass-card">
                <div style="font-size: 1.1rem; font-weight: 700; color: #ffffff; margin-bottom: 0.5rem;">
                    🔑 Gemini API Setup
                </div>
                <div style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6;">
                    1. Navigate to <a href="https://aistudio.google.com/" target="_blank" style="color: #a855f7;">Google AI Studio</a>.<br>
                    2. Click <b>Get API key</b> ➔ <b>Create API key</b>.<br>
                    3. Save in <code>.env</code> file under <code>GEMINI_API_KEY</code>.<br>
                    4. Active model: <code>gemini-flash-lite-latest</code>.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
            <div class="glass-card">
                <div style="font-size: 1.1rem; font-weight: 700; color: #ffffff; margin-bottom: 0.5rem;">
                    📖 Swagger API Docs
                </div>
                <div style="color: #cbd5e1; font-size: 0.88rem; line-height: 1.6;">
                    FastAPI automatically compiles interactive OpenAPI specifications.<br>
                    • Interactive Swagger UI: <a href="http://localhost:8000/docs" target="_blank" style="color: #38bdf8;">http://localhost:8000/docs</a><br>
                    • ReDoc Alternative: <a href="http://localhost:8000/redoc" target="_blank" style="color: #38bdf8;">http://localhost:8000/redoc</a>
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div class="glass-card" style="margin-top: 1rem;">
            <div style="font-size: 1.1rem; font-weight: 700; color: #ffffff; margin-bottom: 0.5rem;">
                💻 Shell Commands Reference
            </div>
    """, unsafe_allow_html=True)

    st.code(
        "# 1. Launch FastAPI Backend Daemon\n"
        "python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000\n\n"
        "# 2. Launch Streamlit UI Dashboard\n"
        "python -m streamlit run frontend/app.py\n\n"
        "# 3. Execute Milestone 2 Automated Unit Tests (25 tests)\n"
        "python -m pytest tests/test_milestone2_agents.py tests/test_schemas.py -v\n\n"
        "# 4. Run Benchmark Consistency Validation Runner\n"
        "python run_agent_validation.py",
        language="bash",
    )
    st.markdown("</div>", unsafe_allow_html=True)
