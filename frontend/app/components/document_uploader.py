"""
Document uploader component.

Allows users to:
  - Upload one or more PDF files
  - See current index status
  - Receive upload confirmation with chunk counts
"""
import streamlit as st

from app.api_client import APIClient, APIClientError


def render_document_uploader(client: APIClient) -> None:
    st.header("📄 Document Management")

    # ── Current status ────────────────────────────────────────────────────
    st.subheader("Index Status")
    try:
        status = client.get_index_status()
        c1, c2, c3 = st.columns(3)
        c1.metric("PDF Files", status.get("total_pdf_files", 0))
        c2.metric("Indexed Chunks", status.get("total_chunks_indexed", 0))
        c3.metric(
            "Vector Store",
            "Ready" if status.get("vector_store_ready") else "Empty",
        )
    except APIClientError as exc:
        st.warning(f"Could not fetch index status: {exc}")

    st.divider()

    # ── File uploader ─────────────────────────────────────────────────────
    st.subheader("Upload PDF Documents")
    st.markdown(
        "Upload one or more PDF files. They will be **automatically chunked and indexed** "
        "into the FAISS vector store and immediately available for chat."
    )

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Maximum file size: 50 MB per file",
    )

    if uploaded_files:
        if st.button("⬆️ Index Selected Files", type="primary", use_container_width=True):
            results = []
            progress = st.progress(0, text="Uploading …")

            for i, uploaded_file in enumerate(uploaded_files):
                progress.progress(
                    (i + 1) / len(uploaded_files),
                    text=f"Indexing '{uploaded_file.name}' …",
                )
                try:
                    result = client.upload_document(
                        file_bytes=uploaded_file.getvalue(),
                        filename=uploaded_file.name,
                    )
                    results.append(("success", uploaded_file.name, result))
                except APIClientError as exc:
                    results.append(("error", uploaded_file.name, str(exc)))

            progress.empty()

            # Show results
            st.subheader("Upload Results")
            for status_type, filename, data in results:
                if status_type == "success":
                    st.success(
                        f"✅ **{filename}** — "
                        f"{data.get('chunks_created', '?')} chunks indexed"
                    )
                else:
                    st.error(f"❌ **{filename}** — {data}")

            st.rerun()  # Refresh status metrics

    st.divider()

    # ── Tips ──────────────────────────────────────────────────────────────
    with st.expander("💡 Tips for best results"):
        st.markdown("""
**Document guidelines:**
- Use text-based PDFs (not scanned images without OCR)
- Recommended: 5–50 page documents
- Multiple files are supported — upload them all at once

**How chunking works:**
- Documents are split into ~1000 character chunks with 200 char overlap
- Each chunk is embedded using `all-MiniLM-L6-v2` (384 dimensions)
- Embeddings are stored in a FAISS index on disk for fast retrieval

**After uploading:**
- Switch to the **💬 Chat** tab and start asking questions
- The system retrieves the most relevant chunks and sends them to DeepSeek
        """)
