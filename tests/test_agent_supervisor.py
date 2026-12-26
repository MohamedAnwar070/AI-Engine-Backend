"""Graph mode: a supervisor routing work to specialised agents (subgraphs)."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.core.errors import BadRequestError
from tests.agent_fakes import tool_call
from tests.agent_helpers import add_math_nodes, chat, make_project

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

AGENTS = [
    {"name": "calculator", "description": "Does arithmetic.", "node_names": ["add_numbers"]},
    {"name": "explainer", "description": "Describes numbers in words.", "node_names": ["describe_number"]},
]


def route(target: str, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[tool_call("RouteDecision", {"next": target, "reason": "test"}, call_id)])


async def test_supervisor_delegates_to_two_specialists_with_isolated_tools(engine, scripted_model):
    project = await make_project("graph-supervisor", engine_mode="graph", agents=AGENTS)
    await add_math_nodes(project)
    model = scripted_model(
        [
            route("calculator", "r1"),
            AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 4, "b": 6}, "s1")]),
            AIMessage(content="The sum is 10."),
            route("explainer", "r2"),
            AIMessage(content="", tool_calls=[tool_call("describe_number", {"value": 10}, "s2")]),
            AIMessage(content="The explainer specialist reports that the number 10 is even."),
            route("FINISH", "r3"),
        ]
    )

    response = await chat(project, "Add 4 and 6 and describe the result.")

    assert response.status == "completed"
    assert "graph=supervisor" in response.debug_info
    assert response.bot_response == "The explainer specialist reports that the number 10 is even."
    # Each model call was bound to exactly the tools of the node that made it.
    bound = [call["bound_tools"] for call in model.log["calls"]]
    assert bound == [
        ["RouteDecision"],
        ["add_numbers"],
        ["add_numbers"],
        ["RouteDecision"],
        ["describe_number"],
        ["describe_number"],
        ["RouteDecision"],
    ]
    # Providers such as Gemini reject a request that ends on an assistant turn.
    assert not any(isinstance(call["messages"][-1], AIMessage) for call in model.log["calls"])
    # The nudge that prevents it is not stored, and a short answer is kept as written.
    from app.agent.checkpoint import get_checkpointer

    saved = get_checkpointer().get({"configurable": {"thread_id": response.conversation_id}})
    stored = saved["channel_values"]["messages"]
    assert [m.content for m in stored if isinstance(m, HumanMessage)] == ["Add 4 and 6 and describe the result."]
    assert "The sum is 10." in [m.content for m in stored]
    handoffs = [item["to"] for item in response.agent_trace if item["event"] == "handoff"]
    assert handoffs == ["calculator", "explainer"]
    executed = [
        (doc["node_name"]) for doc in engine.node_executions.find({"conversation_id": response.conversation_id}).sort("created_at", 1)
    ]
    assert executed == ["add_numbers", "describe_number"]
    tool_events = [(item["agent"], item["tools"]) for item in response.agent_trace if item["node"] == "tools"]
    assert tool_events == [("calculator", ["add_numbers"]), ("explainer", ["describe_number"])]
    assert response.agent_trace[-1]["node"] == "respond"


async def test_supervisor_answers_directly_when_no_specialist_is_needed(engine, scripted_model):
    project = await make_project("graph-supervisor-direct", engine_mode="graph", agents=AGENTS)
    await add_math_nodes(project)
    model = scripted_model([AIMessage(content="Hello! I can add numbers and describe them for you.")])

    response = await chat(project, "hi")

    assert response.bot_response == "Hello! I can add numbers and describe them for you."
    assert len(model.log["calls"]) == 1
    assert engine.node_executions.count_documents({"conversation_id": response.conversation_id}) == 0


async def test_handoff_limit_ends_a_routing_loop(engine, scripted_model, monkeypatch):
    from app.config import Config

    monkeypatch.setattr(Config, "AGENT_MAX_HANDOFFS", 2)
    project = await make_project("graph-supervisor-limit", engine_mode="graph", agents=AGENTS)
    await add_math_nodes(project)
    scripted_model(
        [
            route("calculator", "h1"),
            AIMessage(content="The calculator specialist has nothing to compute for this request."),
            route("calculator", "h2"),
            AIMessage(content="The calculator specialist still has nothing to compute here."),
            route("calculator", "h3-never-used"),
        ]
    )

    response = await chat(project, "loop please")

    events = [item["event"] for item in response.agent_trace if item["node"] == "supervisor"]
    assert events == ["handoff", "handoff", "handoff_limit_reached"]
    assert response.status == "completed"


async def test_agent_referencing_unknown_node_is_rejected(engine, scripted_model):
    project = await make_project(
        "graph-supervisor-bad",
        engine_mode="graph",
        agents=[{"name": "ghost", "description": "x", "node_names": ["does_not_exist"]}],
    )
    scripted_model([])
    with pytest.raises(BadRequestError) as excinfo:
        await chat(project, "hi")
    assert excinfo.value.code == "agent_unknown_node"
