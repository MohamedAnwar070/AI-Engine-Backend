"""Proof that graph mode runs on the real frameworks, not look-alikes."""

import importlib.metadata as metadata

import langgraph.types
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from mcp.server.lowlevel import Server as McpLowLevelServer

from app import services
from app.agent import graph as graph_module
from app.agent import service as agent_service
from app.agent.checkpoint import get_checkpointer, set_checkpointer
from app.mcp_server.server import build_mcp_server
from tests.agent_helpers import add_math_nodes, make_project

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

REQUIRED = ["langgraph", "langchain-core", "langchain-openai", "langgraph-checkpoint-mongodb", "mcp", "langchain-mcp-adapters"]


async def test_required_frameworks_are_installed_at_supported_versions():
    versions = {name: metadata.version(name) for name in REQUIRED}
    assert int(versions["langgraph"].split(".")[0]) >= 1
    assert int(versions["mcp"].split(".")[0]) == 1  # 2.x is not supported by the adapter
    assert all(versions.values())


async def test_engine_code_uses_langgraph_primitives_directly():
    assert graph_module.interrupt is langgraph.types.interrupt
    assert graph_module.Command is langgraph.types.Command
    assert graph_module.ToolNode is ToolNode
    assert isinstance(build_mcp_server("proj_x"), McpLowLevelServer)


async def test_single_agent_project_compiles_to_a_langgraph_state_graph(engine, scripted_model):
    project_id = await make_project("framework-single", engine_mode="graph")
    await add_math_nodes(project_id)
    scripted_model([AIMessage(content="unused")])
    project = await services.get_project_document(project_id)
    nodes = await services.get_nodes_by_project_document(project_id)

    graph = await agent_service.build_project_graph(project, nodes, None, checkpointer=get_checkpointer())

    assert isinstance(graph, CompiledStateGraph)
    assert {"agent", "approval_gate", "tools", "record", "finalize"} <= set(graph.nodes)
    assert isinstance(graph.nodes["tools"].bound, ToolNode)
    assert set(graph.nodes["tools"].bound.tools_by_name) == {"add_numbers", "describe_number"}
    assert isinstance(graph.checkpointer, MongoDBSaver)
    edges = {(edge.source, edge.target, edge.conditional) for edge in graph.get_graph().edges}
    assert ("__start__", "agent", False) in edges
    assert ("agent", "approval_gate", True) in edges and ("agent", "finalize", True) in edges
    assert ("approval_gate", "tools", True) in edges and ("approval_gate", "agent", True) in edges
    assert ("tools", "record", False) in edges and ("record", "agent", False) in edges
    assert ("finalize", "__end__", False) in edges


async def test_supervisor_project_compiles_specialists_as_subgraphs(engine, scripted_model):
    project_id = await make_project(
        "framework-supervisor",
        engine_mode="graph",
        agents=[
            {"name": "calculator", "description": "math", "node_names": ["add_numbers"]},
            {"name": "explainer", "description": "words", "node_names": ["describe_number"]},
        ],
    )
    await add_math_nodes(project_id)
    scripted_model([AIMessage(content="unused")])

    described = await agent_service.describe_project_graph(project_id)

    assert described["graph_name"] == "supervisor"
    assert "subgraph calculator" in described["mermaid"] and "subgraph explainer" in described["mermaid"]
    assert {"supervisor", "respond", "calculator:agent", "explainer:tools"} <= set(described["nodes"])


async def test_default_checkpointer_is_the_mongodb_saver(engine):
    set_checkpointer(None)
    assert isinstance(get_checkpointer(), MongoDBSaver)
