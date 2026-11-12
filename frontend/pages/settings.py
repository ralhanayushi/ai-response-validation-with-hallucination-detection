"""Settings page."""
import streamlit as st


def render():
    st.title("⚙️ Settings")
    st.markdown("Configuration and system information.")
    st.divider()

    st.subheader("Environment Configuration")
    st.markdown("""
Edit your `.env` file in the project root to configure the system:

```env
# Required for LLM evaluation
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.0-flash

# Embedding & Vector DB
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHROMA_PERSIST_DIRECTORY=./data/chroma_db

# Retrieval
TOP_K_RETRIEVAL=5
CHUNK_SIZE=400
CHUNK_OVERLAP=80

# Knowledge Base
KB_DATASETS=truthfulqa,squad
KB_SAMPLE_SIZE=500
```
    """)

    st.subheader("How to Get a Gemini API Key")
    st.markdown("""
1. Go to [Google AI Studio](https://aistudio.google.com/)
2. Sign in with your Google account
3. Click **Create API Key**
4. Copy the key and paste it in your `.env` file as `GEMINI_API_KEY=...`
5. Restart the backend
    """)

    st.subheader("Run Commands")
    st.code(
        "# Start Backend\npython -m uvicorn backend.main:app --reload --port 8000\n\n"
        "# Start Frontend (new terminal)\npython -m streamlit run frontend/app.py\n\n"
        "# Run Tests\npython -m pytest tests/ -v",
        language="bash",
    )

    st.subheader("API Documentation")
    st.markdown(
        "Once the backend is running, visit: [http://localhost:8000/docs](http://localhost:8000/docs)"
    )
