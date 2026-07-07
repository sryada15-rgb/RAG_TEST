import os
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer(auto_error=False)


def verify_api_key(request: Request) -> None:
    enabled = os.getenv("AUTH_ENABLED", "false").lower() == "true"
    if not enabled:
        return

    expected = os.getenv("API_KEY")
    if not expected:
        raise HTTPException(status_code=500, detail="API_KEY is not configured")

    auth_header = request.headers.get("Authorization", "")
    if auth_header != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")
