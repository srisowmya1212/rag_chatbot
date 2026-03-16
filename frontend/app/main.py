"""
Streamlit application entry point.

Run with:
    streamlit run app/main.py
"""
import sys
from pathlib import Path

# Ensure `frontend/` is on sys.path so `from app.xxx` imports work
# regardless of how Streamlit resolves the working directory.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import uuid

import streamlit as st

from app.api_client import APIClient
from app.components.chat_interface import render_chat_interface
from app.components.document_uploader import render_document_uploader
from app.components.sidebar import render_sidebar
from app.config import FrontendSettings

# ── Page configuration (must be first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Production-grade RAG Chatbot powered by DeepSeek AI + FAISS",
    },
)

# ── Cached resources (created once per browser session) ───────────────────────

@st.cache_resource
def _get_settings() -> FrontendSettings:
    return FrontendSettings()


@st.cache_resource
def _get_client(_settings: FrontendSettings) -> APIClient:
    return APIClient(_settings)


# ── Session state initialisation ──────────────────────────────────────────────

def _init_session() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = str(uuid.uuid4())
    if "top_k" not in st.session_state:
        st.session_state.top_k = 5


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    _init_session()

    settings = _get_settings()
    client = _get_client(settings)

    # Header
    st.title("🤖 RAG Chatbot")
    st.caption(
        "Ask questions about your documents — "
        "answers grounded in your data, powered by **DeepSeek AI**"
    )

    # Sidebar
    with st.sidebar:
        render_sidebar(client)

    # Main content tabs
    chat_tab, docs_tab = st.tabs(["💬 Chat", "📄 Manage Documents"])

    with chat_tab:
        render_chat_interface(client)

    with docs_tab:
        render_document_uploader(client)


if __name__ == "__main__":
    main()
