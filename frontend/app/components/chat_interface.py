"""
Chat interface component.

Renders the full conversation history and handles new user input.

Features:
  - Persistent message history via st.session_state
  - Typing spinner during LLM generation
  - Expandable source citations for each answer
  - Processing time display
  - Error messages shown inline
"""
import streamlit as st

from app.api_client import APIClient, APIClientError


def _render_sources(sources: list[dict]) -> None:
    """Render source citations in a collapsible expander."""
    if not sources:
        return

    with st.expander(f"📚 {len(sources)} source(s) cited", expanded=False):
        for i, src in enumerate(sources, start=1):
            import os
            filename = os.path.basename(src.get("source", "Unknown"))
            page = src.get("page", "?")
            score = src.get("score")
            score_str = f" · similarity: {score:.3f}" if score is not None else ""

            st.markdown(
                f"**[{i}] {filename}** — Page {page}{score_str}"
            )
            st.markdown(
                f"> {src.get('content', '')[:300]}{'…' if len(src.get('content', '')) > 300 else ''}"
            )
            if i < len(sources):
                st.markdown("---")


def render_chat_interface(client: APIClient) -> None:
    """Main chat UI component."""

    # ── Render existing message history ───────────────────────────────────
    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                _render_sources(msg["sources"])
                if "processing_time_ms" in msg:
                    st.caption(f"⏱ {msg['processing_time_ms']:.0f}ms")

    # ── User input ────────────────────────────────────────────────────────
    if prompt := st.chat_input("Ask a question about your documents …"):
        # Show the user's message immediately
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Call the API and stream the answer
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer …"):
                try:
                    result = client.chat(
                        question=prompt,
                        conversation_id=st.session_state.conversation_id,
                        top_k=st.session_state.get("top_k", 5),
                    )

                    answer = result.get("answer", "No answer returned.")
                    sources = result.get("sources", [])
                    processing_time_ms = result.get("processing_time_ms", 0)

                    st.markdown(answer)
                    _render_sources(sources)
                    st.caption(f"⏱ {processing_time_ms:.0f}ms")

                    # Persist to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "processing_time_ms": processing_time_ms,
                    })

                except APIClientError as exc:
                    error_msg = f"❌ **Error:** {exc}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })

    # ── Empty state hint ──────────────────────────────────────────────────
    if not st.session_state.get("messages"):
        st.info(
            "👋 **Welcome!** Upload PDF documents in the **Manage Documents** tab, "
            "then ask questions here.",
            icon="💡",
        )
