"""Graph mode: the LangGraph tool-calling loop, end to end.

Real: LangGraph, ToolNode, MongoDB, the Node.js and Python node runtimes.
Scripted: only the chat model's replies.
"""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import services
from app.config import Config
from tests.agent_fakes import tool_call
from tests.agent_helpers import add_math_nodes, chat, make_project

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


async def test_multi_step_loop_runs_javascript_then_python_node(engine, scripted_model):
    project = await make_project("graph-multi-step", engine_mode="graph")
    await add_math_nodes(project)
    model = scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 2, "b": 3}, "c1")]),
            AIMessage(content="", tool_calls=[tool_call("describe_number", {"value": 5}, "c2")]),
            AIMessage(content="2 plus 3 equals 5, and the number 5 is odd according to the tools."),
        ]
    )

    response = await chat(project, "Add 2 and 3, then describe the result.")

    assert response.status == "completed"
    assert response.bot_response.startswith("2 plus 3 equals 5")
    assert "engine=langgraph" in response.debug_info
    # Two different runtimes really executed, in order, within one user turn.
    executions = list(engine.node_executions.find({"conversation_id": response.conversation_id}).sort("created_at", 1))
    assert [doc["node_name"] for doc in executions] == ["add_numbers", "describe_number"]
    assert all(doc["source"] == "chat" for doc in executions)
    assert executions[0]["result"]["sum"] == 5
    assert "odd" in json.dumps(executions[1]["result"])
    # The model was called three times, and saw each tool's real output.
    assert len(model.log["calls"]) == 3
    second_call_tool_messages = [m for m in model.log["calls"][1]["messages"] if isinstance(m, ToolMessage)]
    assert "5" in second_call_tool_messages[-1].content
    assert model.log["bound_tools"][0] == ["add_numbers", "describe_number"]
    # Trace shows the path through the graph nodes.
    events = [(item["node"], item["event"]) for item in response.agent_trace]
    assert events == [
        ("agent", "tool_calls_requested"),
        ("tools", "executed"),
        ("agent", "tool_calls_requested"),
        ("tools", "executed"),
        ("agent", "answered"),
        ("finalize", "model_answer"),
    ]
    assert response.node_executed == "describe_number"
    assert response.execution_metadata is not None
    # Existing engine records are still written.
    conversation = engine.conversations.find_one({"conversation_id": response.conversation_id})
    assert [m["role"] for m in conversation["messages"]] == ["user", "assistant"]
    assert engine.tool_audits.count_documents({"conversation_id": response.conversation_id}) == 1


async def test_thread_memory_comes_from_the_checkpoint(engine, scripted_model):
    project = await make_project("graph-memory", engine_mode="graph")
    await add_math_nodes(project)
    model = scripted_model(
        [
            AIMessage(content="Hello Anwar, it is good to meet you. How can I help you today?"),
            AIMessage(content="You told me your name is Anwar earlier in this same conversation."),
        ]
    )
    first = await chat(project, "My name is Anwar.")
    second = await chat(project, "What is my name?", conversation_id=first.conversation_id)

    assert second.conversation_id == first.conversation_id
    seen = [m.content for m in model.log["calls"][1]["messages"] if isinstance(m, HumanMessage)]
    assert seen == ["My name is Anwar.", "What is my name?"]


async def test_step_limit_stops_a_runaway_loop_and_keeps_history_valid(engine, scripted_model, monkeypatch):
    monkeypatch.setattr(Config, "AGENT_MAX_STEPS", 2)
    project = await make_project("graph-step-limit", engine_mode="graph")
    await add_math_nodes(project)
    model = scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 1, "b": 1}, "l1")]),
            AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 2, "b": 2}, "l2")]),
            AIMessage(content="This reply must never be requested by the graph in the first turn."),
        ]
    )

    response = await chat(project, "Keep adding forever.")

    assert response.status == "completed"
    # Only the first tool call ran; the second was refused by the step limit.
    assert engine.node_executions.count_documents({"conversation_id": response.conversation_id}) == 1
    assert response.agent_trace[-1]["step_limit_reached"] is True
    assert response.agent_trace[-1]["event"] == "grounded_answer"
    assert len(model.log["calls"]) == 2

    # The open tool call was closed, so the next turn's history is well formed.
    follow_up = await chat(project, "Thanks.", conversation_id=response.conversation_id)
    assert follow_up.status == "completed"
    history = model.log["calls"][2]["messages"]
    open_calls = {call["id"] for m in history if isinstance(m, AIMessage) for call in m.tool_calls}
    answered = {m.tool_call_id for m in history if isinstance(m, ToolMessage)}
    assert open_calls == answered == {"l1", "l2"}


async def test_classic_project_does_not_enter_graph_mode(engine, monkeypatch):
    from app.agent import service as agent_service

    async def must_not_run(*args, **kwargs):
        raise AssertionError("classic project was routed to LangGraph")

    async def classic_llm(*args, **kwargs):
        return {"action": "chat", "text_response": "classic pipeline answer", "debug_info": "stub"}

    monkeypatch.setattr(agent_service, "run_graph_chat", must_not_run)
    monkeypatch.setattr(services, "generate_llm_response", classic_llm)
    project = await make_project("classic-untouched")

    response = await chat(project, "hello")

    assert response.bot_response == "classic pipeline answer"
    assert response.status == "completed"
    assert response.agent_trace == []
