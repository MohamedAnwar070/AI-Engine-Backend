"""MCP client side of graph mode.

A graph-mode project may list external MCP servers. Their tools are
discovered with ``langchain-mcp-adapters`` (which speaks MCP through the
official SDK) and handed to the LangGraph agents as ordinary LangChain tools.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple

from langchain_core.tools import BaseTool

from app.agent.tools import REQUIRES_APPROVAL, TOOL_SOURCE
from app.core.errors import BadRequestError
from app.core.logging import get_logger

logger = get_logger(__name__)

_CACHE_TTL_SECONDS = 60.0
_tool_cache: Dict[str, Tuple[float, List[BaseTool]]] = {}


def connection_for(server: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a stored ``McpServerConfig`` into an adapter connection."""
    if server.get("transport") == "streamable_http":
        connection: Dict[str, Any] = {"transport": "streamable_http", "url": server["url"]}
        if server.get("headers"):
            connection["headers"] = dict(server["headers"])
        return connection
    connection = {
        "transport": "stdio",
        "command": server["command"],
        "args": list(server.get("args") or []),
    }
    if server.get("env"):
        # A stdio child does not inherit this process's environment. Start
        # from the SDK's minimal safe set (PATH, SYSTEMROOT, ...) and add only
        # the variables configured for this server, so engine secrets are not
        # handed to the child.
        from mcp.client.stdio import get_default_environment

        connection["env"] = {**get_default_environment(), **server["env"]}
    if server.get("cwd"):
        connection["cwd"] = server["cwd"]
    return connection


def _root_cause(exc: BaseException) -> str:
    """First leaf error inside (possibly nested) exception groups."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


def clear_mcp_tool_cache() -> None:
    _tool_cache.clear()


async def load_server_tools(server: Dict[str, Any]) -> List[BaseTool]:
    """Connect to one MCP server, run ``tools/list`` and wrap the tools."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    name = server["name"]
    key = json.dumps(server, sort_keys=True, default=str)
    cached = _tool_cache.get(key)
    if cached and time.monotonic() - cached[0] < _CACHE_TTL_SECONDS:
        return cached[1]
    client = MultiServerMCPClient({name: connection_for(server)})
    try:
        tools = await client.get_tools(server_name=name)
    except BaseException as exc:  # ExceptionGroup from the SDK's task group included
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        logger.warning(
            "MCP server unavailable",
            extra={"event": "mcp_server_unavailable", "error_code": "mcp_server_unavailable"},
        )
        raise BadRequestError(
            f"MCP server '{name}' is unavailable: {_root_cause(exc)}",
            code="mcp_server_unavailable",
        ) from exc
    for tool in tools:
        tool.metadata = {
            **(tool.metadata or {}),
            TOOL_SOURCE: f"mcp:{name}",
            REQUIRES_APPROVAL: bool(server.get("requires_approval", False)),
        }
    _tool_cache[key] = (time.monotonic(), tools)
    return tools


async def load_mcp_tools(project: Dict[str, Any]) -> Dict[str, List[BaseTool]]:
    """Tools of every MCP server configured on the project, keyed by server name."""
    loaded: Dict[str, List[BaseTool]] = {}
    for server in project.get("mcp_servers") or []:
        loaded[server["name"]] = await load_server_tools(server)
    return loaded
