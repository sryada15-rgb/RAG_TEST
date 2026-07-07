import os

from fastapi import HTTPException, Request


def verify_api_key(request: Request) -> None:
    enabled = os.getenv("AUTH_ENABLED", "false").lower() == "true"
    if not enabled:
        return

    expected = os.getenv("API_KEY")
    if not expected:
        raise HTTPException(status_code=500, detail="API_KEY is not configured")

    auth_header = request.headers.get("Authorization", "")
    api_key_header = request.headers.get("X-API-Key", "")
    provided = ""

    if auth_header.startswith("Bearer "):
        provided = auth_header.split(" ", 1)[1]
    elif api_key_header:
        provided = api_key_header

    if provided != expected:
        raise HTTPException(status_code=401, detail="Unauthorized")
