"""
API key security dependency.

All protected endpoints declare `Depends(verify_api_key)`.
The key is passed in the `X-API-Key` header.
"""
from fastapi import HTTPException, Security, status
from fastapi.security.api_key import APIKeyHeader

from app.config import get_settings

settings = get_settings()

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(_api_key_header)) -> str:
    """Dependency: raises 403 if the API key is invalid or missing."""
    if not api_key or api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing API key. Set the X-API-Key header.",
        )
    return api_key
