"""Loopback-only HTTP lab. Keep private GitHub access in the stdio client."""
import os
import secrets

import uvicorn
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse

from .server import mcp


def create_app(token):
    if len(token) < 32 or not token.isascii() or not token.isalnum():
        raise ValueError("Set DEVPILOT_MCP_TOKEN to a random hex string of at least 32 characters.")
    app = mcp.streamable_http_app()

    async def authenticated(scope, receive, send):
        if scope["type"] == "http":
            actual = Headers(scope=scope).get("authorization", "").encode()
            if not secrets.compare_digest(actual, f"Bearer {token}".encode()):
                denied = PlainTextResponse("Unauthorized", 401, headers={"WWW-Authenticate": "Bearer"})
                return await denied(scope, receive, send)
        await app(scope, receive, send)

    return authenticated


if __name__ == "__main__":
    os.environ.pop("GITHUB_TOKEN", None)
    os.environ.pop("DEVPILOT_APPROVED_ISSUE", None)
    token = os.getenv("DEVPILOT_MCP_TOKEN", "")
    if not token:
        raise SystemExit("Set DEVPILOT_MCP_TOKEN first. See README Lab 6.")
    uvicorn.run(create_app(token), host="127.0.0.1", port=8765)
