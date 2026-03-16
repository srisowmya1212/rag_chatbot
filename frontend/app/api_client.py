"""
HTTP client for the RAG Chatbot backend API.

Wraps all REST calls in one place so the Streamlit components
don't deal with raw HTTP details.
"""
import httpx

from app.config import FrontendSettings


class APIClientError(Exception):
    """Raised when the backend returns an error or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class APIClient:
    def __init__(self, settings: FrontendSettings) -> None:
        self._base = settings.BACKEND_URL
        self._prefix = settings.API_V1_PREFIX
        self._headers = {
            "X-API-Key": settings.API_KEY,
            "Content-Type": "application/json",
        }
        self._timeout = settings.REQUEST_TIMEOUT
        self._upload_timeout = settings.UPLOAD_TIMEOUT

    # ── Helpers ───────────────────────────────────────────────────────────

    def _url(self, path: str) -> str:
        return f"{self._base}{self._prefix}{path}"

    def _handle_error(self, exc: httpx.HTTPStatusError) -> None:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except Exception:
            detail = exc.response.text or str(exc)
        raise APIClientError(detail, status_code=exc.response.status_code) from exc

    # ── Endpoints ─────────────────────────────────────────────────────────

    def get_health(self) -> dict:
        try:
            with httpx.Client(timeout=10) as client:
                resp = client.get(self._url("/health"))
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            self._handle_error(exc)
        except httpx.RequestError as exc:
            raise APIClientError(f"Cannot reach backend: {exc}") from exc

    def chat(self, question: str, conversation_id: str, top_k: int = 5) -> dict:
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    self._url("/chat"),
                    headers=self._headers,
                    json={
                        "question": question,
                        "conversation_id": conversation_id,
                        "top_k": top_k,
                    },
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            self._handle_error(exc)
        except httpx.RequestError as exc:
            raise APIClientError(f"Request failed: {exc}") from exc

    def upload_document(self, file_bytes: bytes, filename: str) -> dict:
        try:
            with httpx.Client(timeout=self._upload_timeout) as client:
                resp = client.post(
                    self._url("/documents/upload"),
                    headers={"X-API-Key": self._headers["X-API-Key"]},
                    files={"file": (filename, file_bytes, "application/pdf")},
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            self._handle_error(exc)
        except httpx.RequestError as exc:
            raise APIClientError(f"Upload failed: {exc}") from exc

    def get_index_status(self) -> dict:
        try:
            with httpx.Client(timeout=10) as client:
                resp = client.get(
                    self._url("/documents/status"),
                    headers=self._headers,
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as exc:
            self._handle_error(exc)
        except httpx.RequestError as exc:
            raise APIClientError(f"Request failed: {exc}") from exc
