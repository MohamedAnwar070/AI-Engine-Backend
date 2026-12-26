"""A chat message must never land in a conversation its sender did not identify.

Every case runs in both engine modes, because they share one resolver.
"""

import pytest
from langchain_core.messages import AIMessage

from app import services
from app.schemas import ChatRequest
from tests.agent_helpers import add_node, make_project

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]

SECRET = "My account number is 5512."
ANSWER = "Thanks for your message. How can I help you with that today?"


@pytest.fixture(params=["classic", "graph"])
def mode(request, monkeypatch, scripted_model):
    async def classic_llm(*args, **kwargs):
        return {"action": "chat", "text_response": ANSWER, "debug_info": "stub"}

    monkeypatch.setattr(services, "generate_llm_response", classic_llm)
    scripted_model([AIMessage(content=ANSWER) for _ in range(4)])
    return request.param


async def say(project, text, **ids):
    return await services.build_chat_response(
        ChatRequest(project_api_id=project, user_message=text, **ids)
    )


def texts(engine, conversation_id):
    stored = engine.conversations.find_one({"conversation_id": conversation_id})
    return [m["content"] for m in stored["messages"] if m["role"] == "user"]


async def test_message_without_ids_starts_its_own_conversation(engine, mode):
    project = await make_project(f"isolation-none-{mode}", engine_mode=mode)
    alice = await say(project, SECRET, session_id="alice")
    stranger = await say(project, "Hello")
    another = await say(project, "Hi")

    assert len({alice.conversation_id, stranger.conversation_id, another.conversation_id}) == 3
    assert texts(engine, stranger.conversation_id) == ["Hello"]
    assert texts(engine, alice.conversation_id) == [SECRET]


async def test_unknown_conversation_id_does_not_open_someone_elses(engine, mode):
    project = await make_project(f"isolation-unknown-{mode}", engine_mode=mode)
    alice = await say(project, SECRET, session_id="alice")
    guess = await say(project, "Hello", conversation_id="conv_does_not_exist")

    assert guess.conversation_id != alice.conversation_id
    assert texts(engine, alice.conversation_id) == [SECRET]


async def test_conversation_of_another_project_or_session_is_not_used(engine, mode):
    first = await make_project(f"isolation-first-{mode}", engine_mode=mode)
    second = await make_project(f"isolation-second-{mode}", engine_mode=mode)
    alice = await say(first, SECRET, session_id="alice")
    other_project = await say(second, "Hello", conversation_id=alice.conversation_id)
    other_session = await say(first, "Hello", conversation_id=alice.conversation_id, session_id="bob")

    assert alice.conversation_id not in {other_project.conversation_id, other_session.conversation_id}
    assert texts(engine, alice.conversation_id) == [SECRET]


async def test_the_right_caller_still_continues_their_conversation(engine, mode):
    project = await make_project(f"isolation-continue-{mode}", engine_mode=mode)
    first = await say(project, "one", session_id="alice")
    by_session = await say(project, "two", session_id="alice")
    by_id = await say(project, "three", conversation_id=first.conversation_id)
    fresh = await say(project, "four", session_id="alice", force_new=True)

    assert by_session.conversation_id == by_id.conversation_id == first.conversation_id
    assert texts(engine, first.conversation_id) == ["one", "two", "three"]
    assert fresh.conversation_id != first.conversation_id


async def test_session_with_no_match_falls_back_to_its_own_conversation(engine, mode):
    project = await make_project(f"isolation-own-{mode}", engine_mode=mode)
    alice = await say(project, SECRET, session_id="alice")
    bob = await say(project, "bob one", session_id="bob")
    again = await say(project, "bob two", conversation_id=alice.conversation_id, session_id="bob")

    assert again.conversation_id == bob.conversation_id
    assert texts(engine, alice.conversation_id) == [SECRET]


async def test_long_conversation_keeps_its_owner_when_it_restarts(engine, monkeypatch):
    async def classic_llm(*args, **kwargs):
        return {"action": "chat", "text_response": ANSWER, "debug_info": "stub"}

    monkeypatch.setattr(services, "generate_llm_response", classic_llm)
    monkeypatch.setattr(services.Config, "CONVERSATION_MESSAGE_LIMIT", 2)
    project = await make_project("isolation-rotation")
    first = await say(project, "one", session_id="alice")
    # Continues with only the conversation id, as the API guide suggests.
    restarted = await say(project, "two", conversation_id=first.conversation_id)

    assert restarted.conversation_reset is True
    stored = engine.conversations.find_one({"conversation_id": restarted.conversation_id})
    assert stored["session_id"] == "alice"


async def test_tool_result_is_not_reused_for_another_conversation(engine):
    project = await make_project("isolation-cache")
    code = "async function executeNode(inputs) { return { ticket: Math.random() }; }"
    await add_node(project, "create_ticket", "Create a ticket.", {"subject": "string"}, code, "javascript")

    async def run(conversation_id):
        return await services.execute_named_node(
            project, "create_ticket", {"subject": "login"}, source="chat", conversation_id=conversation_id
        )

    alice, alice_again, bob = await run("conv_a"), await run("conv_a"), await run("conv_b")

    assert alice_again.metadata.cache_hit is True
    assert bob.metadata.cache_hit is False
    assert bob.result["ticket"] != alice.result["ticket"]
