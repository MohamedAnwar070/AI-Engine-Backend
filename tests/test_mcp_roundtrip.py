"""MCP: the engine as an MCP server, and a graph-mode project as an MCP client.

The stdio tests start the engine's MCP server as a real subprocess and talk
to it with the official MCP SDK client over JSON-RPC.
"""

import json
import os
import sys

import httpx
import pytest
from langchain_core.messages import AIMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from app.agent import service as agent_service
from app.agent.mcp_client import clear_mcp_tool_cache
from app.config import Config
from tests.agent_fakes import tool_call
from tests.agent_helpers import (
    BACKEND_DIR,
    add_math_nodes,
    add_refund_node,
    chat,
    make_project,
    mcp_server_config,
    mcp_stdio_args,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


def server_params(project_api_id: str) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=mcp_stdio_args(project_api_id),
        cwd=BACKEND_DIR,
        env=dict(os.environ),
    )


async def test_engine_mcp_server_over_stdio_handshake_list_and_call(engine):
    project = await make_project("mcp-served")
    await add_math_nodes(project)

    async with stdio_client(server_params(project)) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init = await session.initialize()
            assert init.serverInfo.name == "perfect-engine"
            assert init.capabilities.tools is not None

            listed = await session.list_tools()
            by_name = {tool.name: tool for tool in listed.tools}
            assert set(by_name) == {"add_numbers", "describe_number"}
            assert by_name["add_numbers"].inputSchema["required"] == ["a", "b"]
            assert by_name["add_numbers"].inputSchema["properties"]["a"]["type"] == "number"

            result = await session.call_tool("add_numbers", {"a": 7, "b": 8})
            assert result.isError is False
            assert json.loads(result.content[0].text)["sum"] == 15

            # The SDK validates arguments against the advertised schema.
            invalid = await session.call_tool("add_numbers", {"a": "seven"})
            assert invalid.isError is True

    # The call ran inside the server subprocess and was recorded by the engine.
    recorded = engine.node_executions.find_one({"project_api_id": project, "node_name": "add_numbers"})
    assert recorded["source"] == "api" and recorded["result"]["sum"] == 15


async def test_graph_project_calls_another_projects_tool_through_mcp(engine, scripted_model):
    clear_mcp_tool_cache()
    served = await make_project("mcp-provider")
    await add_math_nodes(served)
    consumer = await make_project(
        "mcp-consumer",
        engine_mode="graph",
        mcp_servers=[mcp_server_config("engine_a", served)],
    )  # note: the consumer has no nodes of its own

    discovered = await agent_service.list_project_mcp_tools(consumer)
    assert {(tool.server, tool.name) for tool in discovered} == {
        ("engine_a", "add_numbers"),
        ("engine_a", "describe_number"),
    }

    model = scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 30, "b": 12}, "m1")]),
            AIMessage(content="The remote add_numbers tool returned 42 for the sum of 30 and 12."),
        ]
    )
    response = await chat(consumer, "Add 30 and 12 using the remote tool.")

    assert response.status == "completed"
    assert model.log["bound_tools"][0] == ["add_numbers", "describe_number"]
    tools_event = next(item for item in response.agent_trace if item["node"] == "tools")
    assert tools_event["statuses"] == ["success"]
    assert "42" in json.dumps(response.node_result)
    # The consumer executed nothing locally; the provider project did, via MCP.
    assert engine.node_executions.count_documents({"project_api_id": consumer}) == 0
    remote = engine.node_executions.find_one({"project_api_id": served, "input_data.a": 30})
    assert remote["result"]["sum"] == 42 and remote["source"] == "api"


async def test_mcp_server_marked_for_approval_pauses_before_remote_call(engine, scripted_model):
    clear_mcp_tool_cache()
    served = await make_project("mcp-provider-gated")
    await add_refund_node(served)
    consumer = await make_project(
        "mcp-consumer-gated",
        engine_mode="graph",
        mcp_servers=[mcp_server_config("billing", served, requires_approval=True)],
    )
    scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("issue_refund", {"order_id": "B-2", "amount": 9}, "m2")]),
            AIMessage(content="The remote refund of 9 for order B-2 was issued after approval."),
        ]
    )

    paused = await chat(consumer, "Refund B-2 for 9.")
    assert paused.status == "awaiting_approval"
    assert engine.node_executions.count_documents({"project_api_id": served}) == 0

    done = await agent_service.resume_graph_run(paused.conversation_id, approved=True)
    assert done.status == "completed"
    assert engine.node_executions.count_documents({"project_api_id": served}) == 1


async def test_engine_mcp_server_over_streamable_http_with_auth(engine, monkeypatch):
    from app.core.security import create_access_token
    from app.mcp_server.http import McpHttpApp

    monkeypatch.setattr(Config, "AUTH_ENABLED", True)
    monkeypatch.setattr(Config, "JWT_SECRET_KEY", "x" * 48)
    monkeypatch.setattr(Config, "ADMIN_EMAIL", "admin@example.test")
    project = await make_project("mcp-http")
    await add_math_nodes(project)
    mcp_app = McpHttpApp()

    def http_client(headers=None) -> httpx.AsyncClient:
        # In-process ASGI transport: real HTTP semantics, no socket needed.
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mcp_app),
            base_url="http://127.0.0.1",
            headers=headers,
        )

    async with mcp_app.lifespan():
        # No token: rejected by the engine before the MCP layer is reached.
        async with http_client() as raw:
            denied = await raw.post("/", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert denied.status_code == 401

        token = create_access_token("admin", "admin")
        headers = {"Authorization": f"Bearer {token}", "X-Project-Id": project}
        async with http_client(headers) as authed:
            async with streamable_http_client("http://127.0.0.1/", http_client=authed) as (
                read_stream,
                write_stream,
                _,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    init = await session.initialize()
                    assert init.serverInfo.name == "perfect-engine"
                    listed = await session.list_tools()
                    assert {tool.name for tool in listed.tools} == {"add_numbers", "describe_number"}
                    result = await session.call_tool("add_numbers", {"a": 1.5, "b": 2})
                    assert json.loads(result.content[0].text)["sum"] == 3.5
