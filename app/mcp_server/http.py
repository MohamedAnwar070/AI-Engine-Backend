"""Streamable-HTTP transport for the MCP server, mounted inside FastAPI.

One endpoint, ``/mcp``, serves every project. The project comes from the
``X-Project-Id`` header (or ``?project=``), and the caller must present the
engine's bearer token and hold the ``mcp:use`` permission.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any, AsyncIterator, Optional

from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from app.auth import get_current_principal
from app.core.errors import AppError
from app.core.permissions import role_has_permission
from app.mcp_server.server import build_mcp_server

_current_project: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "mcp_project", default=None
)


class McpHttpApp:
    """ASGI app: authenticate, pick the project, hand over to the MCP SDK."""

    def __init__(self) -> None:
        self._server = build_mcp_server(resolve_project=lambda: _current_project.get() or "")
        # Stateless: each request is self-contained, so no session affinity
        # is needed and the endpoint works behind any number of workers.
        self._manager = StreamableHTTPSessionManager(
            app=self._server, json_response=True, stateless=True
        )

    @contextlib.asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        async with self._manager.run():
            yield

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return
        request = Request(scope, receive)
        try:
            from fastapi.security.utils import get_authorization_scheme_param
            from fastapi.security import HTTPAuthorizationCredentials

            scheme, token = get_authorization_scheme_param(request.headers.get("authorization"))
            credentials: Any = (
                HTTPAuthorizationCredentials(scheme=scheme, credentials=token) if token else None
            )
            principal = await get_current_principal(credentials)
            if not role_has_permission(principal.role, "mcp:use"):
                raise AppError("Permission denied", code="forbidden", status_code=403)
        except AppError as exc:
            await JSONResponse(
                {"success": False, "error": {"code": exc.code, "message": exc.message}},
                status_code=exc.status_code,
            )(scope, receive, send)
            return

        project = request.headers.get("x-project-id") or request.query_params.get("project")
        if not project:
            await JSONResponse(
                {"success": False, "error": {"code": "project_required", "message": "Send X-Project-Id"}},
                status_code=400,
            )(scope, receive, send)
            return
        token_ = _current_project.set(project)
        try:
            await self._manager.handle_request(scope, receive, send)
        finally:
            _current_project.reset(token_)
