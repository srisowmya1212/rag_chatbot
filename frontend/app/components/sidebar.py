"""
Sidebar component.

Displays:
  - Backend connection status (live health check)
  - Vector store statistics
  - Conversation controls (clear chat, adjust top-k)
"""
import streamlit as st

from app.api_client import APIClient, APIClientError


def render_sidebar(client: APIClient) -> None:
    st.header("⚙️ Settings & Status")

    # ── Backend health ────────────────────────────────────────────────────
    st.subheader("🔌 Backend Status")
    try:
        health = client.get_health()
        vs_ready = health.get("vector_store_ready", False)

        col1, col2 = st.columns(2)
        col1.metric("API", "🟢 Online")
        col2.metric("Index", "🟢 Ready" if vs_ready else "🔴 Empty")

        st.caption(
            f"v{health.get('version', '?')} · "
            f"{health.get('environment', '?').upper()}"
        )

    except APIClientError as exc:
        st.error(f"🔴 Backend unreachable\n\n{exc}")
        st.caption("Make sure the backend is running on http://localhost:8000")

    st.divider()

    # ── Index stats ───────────────────────────────────────────────────────
    st.subheader("📊 Index Statistics")
    try:
        status = client.get_index_status()
        st.metric("PDF Documents", status.get("total_pdf_files", 0))
        st.metric("Indexed Chunks", status.get("total_chunks_indexed", 0))
    except APIClientError:
        st.caption("Statistics unavailable")

    st.divider()

    # ── Retrieval settings ────────────────────────────────────────────────
    st.subheader("🔧 Retrieval Settings")
    st.session_state.top_k = st.slider(
        "Chunks to retrieve (top-k)",
        min_value=1,
        max_value=15,
        value=st.session_state.get("top_k", 5),
        help="More chunks = more context for the LLM but slower response.",
    )

    st.divider()

    # ── Conversation controls ─────────────────────────────────────────────
    st.subheader("💬 Conversation")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        import uuid
        st.session_state.messages = []
        st.session_state.conversation_id = str(uuid.uuid4())
        st.success("Chat cleared!")
        st.rerun()

    st.divider()
    st.caption("Powered by DeepSeek AI + FAISS + sentence-transformers")
