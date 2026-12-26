"""Build an MCP server whose tools are a project's nodes.

Uses the low-level ``Server`` from the official MCP Python SDK, because the
tool list is not known at import time: it is read from MongoDB on every
``tools/list`` request, so nodes added in the admin console appear without
restarting the server.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

import mcp.types as types
from mcp.server.lowlevel import Server

from app.agent.tools import build_args_schema

SERVER_NAME = "perfect-engine"

ProjectResolver = Callable[[], str]


def node_to_mcp_tool(node: Dict[str, Any]) -> types.Tool:
    schema = build_args_schema(node).model_json_schema()
    schema.pop("title", None)
    return types.Tool(
        name=node["name"],
        description=(node.get("description") or node["name"])[:1000],
        inputSchema=schema,
    )


def build_mcp_server(
    project_api_id: Optional[str] = None,
    *,
    resolve_project: Optional[ProjectResolver] = None,
) -> Server:
    """Create an MCP server bound to one project.

    ``project_api_id`` fixes the project (stdio). ``resolve_project`` reads it
    per request instead (HTTP, where one endpoint serves many projects).
    """
    server: Server = Server(SERVER_NAME, version="2.2.0")

    def _project() -> str:
        value = resolve_project() if resolve_project else project_api_id
        if not value:
            raise ValueError("No project selected for this MCP session")
        return value

    @server.list_tools()
    async def list_tools() -> List[types.Tool]:
        from app.services import get_nodes_by_project_document, get_project_document

        project = _project()
        await get_project_document(project)
        nodes = await get_nodes_by_project_document(project)
        return [node_to_mcp_tool(node) for node in nodes]

    @server.call_tool()
    async def call_tool(name: str, arguments: Dict[str, Any]) -> List[types.TextContent]:
        from app.services import execute_named_node

        response = await execute_named_node(_project(), name, arguments or {}, source="api")
        status = response.metadata.status
        text = json.dumps(response.result, ensure_ascii=False, default=str)
        if status not in {"success", "cached"}:
            # Raising makes the SDK return a tool result flagged isError.
            raise RuntimeError(f"{name} failed ({status}): {text[:500]}")
        return [types.TextContent(type="text", text=text)]

    return server
