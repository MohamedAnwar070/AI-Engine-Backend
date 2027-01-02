"""Run an HTTP tool: fill in its request template, call the API, shape the result.

Templates may contain three kinds of placeholder:

* ``{{field}}``     a tool input, chosen by the model
* ``{{env:NAME}}``  a secret from the server's environment
* ``{{user.id}}``   the signed-in end user (also ``email``, ``name``, ``token``)

All of them are filled in one pass over the *template*. Inserted values are
never scanned again, so text typed by a user cannot smuggle in a placeholder
and have the server replace it with a secret or with somebody's identity.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional
from urllib.parse import quote, urljoin, urlsplit
from uuid import uuid4

import httpx

from app.core.errors import BadRequestError

USER_FIELDS = ("id", "email", "name", "token")

_PLACEHOLDER = re.compile(r"\{\{\s*(env:|user\.)?([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_READ_ONLY_METHODS = {"GET", "HEAD"}
_MAX_REDIRECTS = 3

# The engine's own secrets. A tool has no reason to send these anywhere.
_BLOCKED_ENV = {
    "JWT_SECRET_KEY",
    "LLM_KEY_ENCRYPTION_KEY",
    "ADMIN_PASSWORD_HASH",
    "MONGODB_URL",
    "REDIS_URL",
}


def is_read_only(http_config: Optional[Dict[str, Any]]) -> bool:
    return str((http_config or {}).get("method", "POST")).upper() in _READ_ONLY_METHODS


def user_fields_used(http_config: Optional[Dict[str, Any]]) -> set[str]:
    """Which facts about the end user this tool needs before it can run."""
    text = json.dumps(http_config or {}, default=str)
    return {name for kind, name in _PLACEHOLDER.findall(text) if kind == "user."}


class _Unfilled(Exception):
    """A whole-value placeholder whose optional input was not given."""


class _Renderer:
    def __init__(self, inputs: Dict[str, Any], user: Optional[Dict[str, Any]]) -> None:
        self.inputs = inputs
        self.user = user or {}
        self.missing_env: list[str] = []
        self.missing_user: list[str] = []

    def _value(self, kind: str, name: str) -> Any:
        if kind == "env:":
            value = "" if name.upper() in _BLOCKED_ENV else os.getenv(name, "")
            if not value and name not in self.missing_env:
                self.missing_env.append(name)
            return value
        if kind == "user.":
            value = self.user.get(name) if name in USER_FIELDS else None
            if not value and name not in self.missing_user:
                self.missing_user.append(name)
            return value or ""
        if self.inputs.get(name) is None:
            raise _Unfilled(name)
        return self.inputs[name]

    def text(self, template: str) -> str:
        def replace(match: re.Match) -> str:
            try:
                return str(self._value(match.group(1) or "", match.group(2)))
            except _Unfilled:
                return match.group(0)

        return _PLACEHOLDER.sub(replace, template)

    def url(self, template: str) -> str:
        def replace(match: re.Match) -> str:
            kind = match.group(1) or ""
            try:
                value = str(self._value(kind, match.group(2)))
            except _Unfilled as exc:
                raise BadRequestError(
                    f"The input '{exc}' is needed for this request", code="http_input_missing"
                ) from exc
            if kind == "env:":
                return value  # usually the base address itself
            if kind == "user." and not value:
                return ""  # reported below as a missing identity
            # "." and ".." survive encoding and would point at another endpoint.
            if value.strip() in {"", ".", ".."}:
                raise BadRequestError(
                    f"The value for '{match.group(2)}' is not valid", code="http_input_invalid"
                )
            return quote(value, safe="")

        return _PLACEHOLDER.sub(replace, template)

    def data(self, template: Any, *, keep_types: bool) -> Any:
        if isinstance(template, str):
            whole = _PLACEHOLDER.fullmatch(template.strip())
            if whole:
                value = self._value(whole.group(1) or "", whole.group(2))
                return value if keep_types else str(value)
            return self.text(template)
        if isinstance(template, list):
            return [self.data(item, keep_types=keep_types) for item in template]
        if isinstance(template, dict):
            filled = {}
            for key, item in template.items():
                try:
                    filled[key] = self.data(item, keep_types=keep_types)
                except _Unfilled:
                    continue  # an optional field that was not given
            return filled
        return template


def _failure(worker_id: str, message: str, name: str) -> Dict[str, Any]:
    return {
        "ok": False,
        "worker_id": worker_id,
        "error": {"message": message, "name": name},
        "logs": [],
    }


async def execute_http_tool(
    http_config: Dict[str, Any],
    input_data: Dict[str, Any],
    *,
    timeout_ms: int,
    user: Optional[Dict[str, Any]] = None,
    idempotency_key: Optional[str] = None,
) -> Dict[str, Any]:
    if not http_config:
        raise BadRequestError(
            "http_config is required for http runtime nodes",
            code="http_config_required",
        )

    method = str(http_config.get("method", "POST")).upper()
    render = _Renderer(input_data, user)
    url = render.url(str(http_config.get("url") or "").strip())
    headers_template = http_config.get("headers")
    headers = render.data(
        headers_template if isinstance(headers_template, dict) else {}, keep_types=False
    )
    query_template = http_config.get("query_template") or {}
    # Types are kept so lists repeat the key and booleans become true/false.
    query = render.data(query_template, keep_types=True)
    body_template = http_config.get("body_template")
    if body_template is None:
        body: Any = input_data
    else:
        body = render.data(body_template, keep_types=http_config.get("body_mode") == "json")

    if render.missing_env:
        raise BadRequestError(
            "Business connector env var(s) not set on the server: "
            + ", ".join(sorted(render.missing_env)),
            code="http_env_missing",
        )
    if render.missing_user:
        raise BadRequestError(
            "This tool only works for a signed-in user", code="user_identity_required"
        )
    if not url:
        raise BadRequestError("http_config.url is required", code="http_url_required")
    if any("\r" in str(v) or "\n" in str(v) for v in headers.values()):
        raise BadRequestError("A header value is not valid", code="http_input_invalid")
    if idempotency_key and not any(k.lower() == "idempotency-key" for k in headers):
        # Lets an API that supports it refuse the same action a second time.
        headers["Idempotency-Key"] = idempotency_key

    request: Dict[str, Any] = {"headers": headers}
    if method in {"GET", "DELETE", "HEAD"}:
        if query_template:
            request["params"] = query
        else:
            request["params"] = body if isinstance(body, dict) else None
    else:
        request["json"] = body
        if query:
            request["params"] = query

    # httpx replaces the address's own query with ``params``. Keep both, and let
    # the address win: it may hold {{user.id}}, which no input may override.
    params = request.pop("params", None)
    if params:
        fixed = httpx.URL(url).params
        request["params"] = httpx.QueryParams(params).merge(fixed) if fixed else params

    timeout = max(timeout_ms / 1000.0, 0.1)
    worker_id = f"http-{uuid4().hex[:8]}"
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            response = await client.request(method, url, **request)
            for _ in range(_MAX_REDIRECTS):
                if not getattr(response, "is_redirect", False):
                    break
                target = urljoin(url, response.headers.get("location", ""))
                # Headers may carry keys or a user's token: never take them to
                # another host, and never repeat an action by following along.
                same_host = urlsplit(target)[:2] == urlsplit(url)[:2]
                if not same_host or (
                    method not in _READ_ONLY_METHODS and response.status_code not in {307, 308}
                ):
                    return _failure(
                        worker_id, "The API answered with a redirect that is not followed", "RedirectError"
                    )
                url = target
                request.pop("params", None)  # already part of the new address
                response = await client.request(method, url, **request)
    except httpx.TimeoutException:
        return _failure(worker_id, "HTTP request timed out", "TimeoutError")
    except Exception as exc:
        return _failure(worker_id, str(exc), type(exc).__name__)

    content_type = response.headers.get("content-type", "")
    try:
        parsed: Any = response.json() if "json" in content_type else response.text
    except Exception:
        parsed = response.text

    if response.is_success:
        if isinstance(parsed, dict):
            result = {
                **parsed,
                "success": parsed.get("success", True),
                "status_code": response.status_code,
            }
        else:
            result = {
                "success": True,
                "status_code": response.status_code,
                "body": parsed,
            }
        return {"ok": True, "worker_id": worker_id, "result": result, "logs": []}

    preview = (parsed if isinstance(parsed, str) else json.dumps(parsed, default=str))[:500]
    return {
        **_failure(worker_id, f"HTTP {response.status_code}: {preview}", "HttpError"),
        "result": {
            "success": False,
            "status_code": response.status_code,
            "body": parsed,
            "error": f"HTTP {response.status_code}",
        },
    }
