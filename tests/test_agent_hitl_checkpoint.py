"""Graph mode: checkpointing in MongoDB, human approval, and recovery."""

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import service as agent_service
from app.agent.checkpoint import get_checkpointer, set_checkpointer
from app.config import Config
from app.core.errors import BadRequestError
from tests.agent_fakes import tool_call
from tests.agent_helpers import add_math_nodes, add_refund_node, chat, make_project

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

REFUND = {"order_id": "A-17", "amount": 40}


async def refund_project(name: str) -> str:
    project = await make_project(name, engine_mode="graph")
    await add_refund_node(project)
    await add_math_nodes(project)
    return project


def executions(engine, conversation_id: str) -> int:
    return engine.node_executions.count_documents({"conversation_id": conversation_id})


async def test_run_pauses_for_approval_then_executes_after_approve(engine, scripted_model):
    project = await refund_project("graph-hitl-approve")
    model = scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("issue_refund", REFUND, "p1")]),
            AIMessage(content="The refund of 40 for order A-17 has been issued successfully."),
        ]
    )

    paused = await chat(project, "Refund order A-17 for 40.")

    assert paused.status == "awaiting_approval"
    assert paused.pending_approval["tool_calls"] == [{"id": "p1", "name": "issue_refund", "args": REFUND}]
    assert executions(engine, paused.conversation_id) == 0  # nothing ran yet
    # The paused state is durable: it is in MongoDB, written by LangGraph's checkpointer.
    checkpoints = engine[Config.AGENT_CHECKPOINT_COLLECTION].count_documents({"thread_id": paused.conversation_id})
    assert checkpoints >= 2
    state = await agent_service.get_run_state(paused.conversation_id)
    assert state.status == "awaiting_approval"
    assert state.next_nodes == ["approval_gate"]

    # A new chat message cannot skip the pending decision or consume a model call.
    again = await chat(project, "Did it work?", conversation_id=paused.conversation_id)
    assert again.status == "awaiting_approval"
    assert len(model.log["calls"]) == 1

    done = await agent_service.resume_graph_run(paused.conversation_id, approved=True)

    assert done.status == "completed"
    assert done.node_executed == "issue_refund"
    assert done.node_result["refunded"] is True
    assert executions(engine, paused.conversation_id) == 1
    assert [item["event"] for item in done.agent_trace if item["node"] == "approval_gate"] == ["approved"]
    audit = engine.governance_audits.find_one({"resource_id": paused.conversation_id})
    assert audit["action"] == "agent_tool_approved"
    assert (await agent_service.get_run_state(paused.conversation_id)).status == "idle"
    with pytest.raises(BadRequestError) as excinfo:
        await agent_service.resume_graph_run(paused.conversation_id, approved=True)
    assert excinfo.value.code == "no_pending_approval"


async def test_rejected_action_is_not_executed_and_model_is_told(engine, scripted_model):
    project = await refund_project("graph-hitl-reject")
    model = scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("issue_refund", REFUND, "p2")]),
            AIMessage(content="I did not issue the refund because the operator declined the request."),
        ]
    )
    paused = await chat(project, "Refund order A-17 for 40.")

    done = await agent_service.resume_graph_run(paused.conversation_id, approved=False, reason="over limit")

    assert done.status == "completed"
    assert executions(engine, paused.conversation_id) == 0
    assert done.node_executed is None
    told = [m for m in model.log["calls"][1]["messages"] if isinstance(m, ToolMessage)]
    assert told[-1].tool_call_id == "p2"
    assert "rejected" in told[-1].content and "over limit" in told[-1].content
    assert engine.governance_audits.find_one({"resource_id": paused.conversation_id})["action"] == "agent_tool_rejected"


async def test_paused_run_survives_a_process_restart(engine, scripted_model):
    project = await refund_project("graph-hitl-restart")
    scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("issue_refund", REFUND, "p3")]),
            AIMessage(content="The refund of 40 for order A-17 has been issued successfully."),
        ]
    )
    paused = await chat(project, "Refund order A-17 for 40.")
    before = get_checkpointer()

    # Simulate a restart: drop the in-process checkpointer (and its Mongo
    # client). The graph object is rebuilt on every request anyway, so the
    # only thing left that knows about the run is the database.
    set_checkpointer(None)
    after = get_checkpointer()
    assert after is not before

    done = await agent_service.resume_graph_run(paused.conversation_id, approved=True)

    assert done.status == "completed"
    assert executions(engine, paused.conversation_id) == 1


async def test_failed_run_is_recovered_from_its_checkpoint_without_rerunning_tools(engine, scripted_model):
    project = await refund_project("graph-recover")
    model = scripted_model(
        [AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 20, "b": 22}, "f1")])]
        # No second reply: the model "provider" fails after the tool has run.
    )
    with pytest.raises(AssertionError, match="ran out of scripted replies"):
        await chat(project, "Add 20 and 22.", session_id="recover-session")

    conversation = engine.conversations.find_one({"project_api_id": project, "session_id": "recover-session"})
    conversation_id = conversation["conversation_id"]
    assert executions(engine, conversation_id) == 1
    state = await agent_service.get_run_state(conversation_id)
    assert state.status == "running" and state.next_nodes == ["agent"]

    model.script.append(AIMessage(content="The sum of 20 and 22 is 42, as computed by the add tool."))
    done = await agent_service.recover_graph_run(conversation_id)

    assert done.status == "completed"
    assert done.bot_response.startswith("The sum of 20 and 22 is 42")
    assert executions(engine, conversation_id) == 1  # the tool was not run a second time
    assert "recovered=1" in done.debug_info


async def test_checkpoint_history_lists_each_step_newest_first(engine, scripted_model):
    project = await refund_project("graph-history")
    scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 1, "b": 2}, "g1")]),
            AIMessage(content="One plus two equals three, according to the add_numbers tool."),
        ]
    )
    response = await chat(project, "Add 1 and 2.")

    history = await agent_service.get_run_history(response.conversation_id, limit=50)

    steps = [item.step for item in history]
    assert steps == sorted(steps, reverse=True)
    assert len(history) >= 6  # input + agent + gate + tools + record + agent + finalize
    assert history[0].next_nodes == []
    assert history[0].message_count == 4  # human, ai tool call, tool result, ai answer
    assert any(item.next_nodes == ["tools"] for item in history)


async def test_approval_flow_through_the_http_api(engine, scripted_model, monkeypatch):
    """Same flow as above, but through the FastAPI routes and permission guards."""
    import httpx

    from app.main import app

    project = await refund_project("graph-hitl-http")
    scripted_model(
        [
            AIMessage(content="", tool_calls=[tool_call("issue_refund", REFUND, "h1")]),
            AIMessage(content="The refund of 40 for order A-17 has been issued successfully."),
        ]
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://engine.test") as client:
        monkeypatch.setattr(Config, "AUTH_ENABLED", False)
        chat_response = await client.post(
            "/api/chat", json={"project_api_id": project, "user_message": "Refund A-17 for 40.", "force_new": True}
        )
        assert chat_response.status_code == 200
        body = chat_response.json()
        assert body["status"] == "awaiting_approval"
        conversation_id = body["conversation_id"]

        state = await client.get(f"/api/agent/runs/{conversation_id}/state")
        assert state.status_code == 200 and state.json()["status"] == "awaiting_approval"

        # With auth on and no token, the approval endpoint is closed.
        monkeypatch.setattr(Config, "AUTH_ENABLED", True)
        denied = await client.post(f"/api/agent/runs/{conversation_id}/resume", json={"approved": True})
        assert denied.status_code == 401
        assert executions(engine, conversation_id) == 0

        monkeypatch.setattr(Config, "AUTH_ENABLED", False)
        resumed = await client.post(f"/api/agent/runs/{conversation_id}/resume", json={"approved": True})
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "completed"
        assert resumed.json()["node_executed"] == "issue_refund"
        assert executions(engine, conversation_id) == 1

        history = await client.get(f"/api/agent/runs/{conversation_id}/history", params={"limit": 5})
        assert history.status_code == 200 and len(history.json()) == 5

        graph = await client.get(f"/api/projects/{project}/agent/graph")
        assert graph.status_code == 200 and "approval_gate" in graph.json()["mermaid"]

        # Project and node responses carry the new fields (strict response models).
        fetched = await client.get(f"/api/projects/{project}")
        assert fetched.status_code == 200 and fetched.json()["engine_mode"] == "graph"
        nodes = await client.get(f"/api/projects/{project}/nodes")
        flags = {node["name"]: node["requires_approval"] for node in nodes.json()}
        assert flags == {"issue_refund": True, "add_numbers": False, "describe_number": False}


async def test_expired_provider_key_gives_a_clear_error_and_a_recoverable_run(engine, monkeypatch):
    """A 401 from the provider becomes a readable 502, and the run can continue later."""
    import httpx
    import openai

    from app.agent import models as agent_models
    from app.main import app
    from tests.agent_fakes import ScriptedChatModel

    class ExpiredKeyModel(ScriptedChatModel):
        def _generate(self, *args, **kwargs):
            request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
            raise openai.AuthenticationError(
                "key sk-secret has expired", response=httpx.Response(401, request=request), body=None
            )

    current = {"model": ExpiredKeyModel()}

    async def fake_build_chat_models(project):
        return [current["model"]]

    monkeypatch.setattr(agent_models, "build_chat_models", fake_build_chat_models)
    monkeypatch.setattr(Config, "AUTH_ENABLED", False)
    project = await refund_project("graph-expired-key")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://engine.test") as client:
        failed = await client.post(
            "/api/chat", json={"project_api_id": project, "user_message": "Hello there.", "session_id": "expired"}
        )
        assert failed.status_code == 502
        assert failed.json()["error"]["code"] == "llm_provider_auth_failed"
        assert "sk-secret" not in failed.text

        conversation = engine.conversations.find_one({"project_api_id": project})
        current["model"] = ScriptedChatModel(
            script=[AIMessage(content="Hello! The provider key works again, so I can answer you now.")]
        )
        recovered = await client.post(f"/api/agent/runs/{conversation['conversation_id']}/recover")
        assert recovered.status_code == 200
        assert recovered.json()["bot_response"].startswith("Hello! The provider key works again")
