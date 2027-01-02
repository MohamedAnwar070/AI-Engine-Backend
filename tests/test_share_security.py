"""Attacks and accidents on share links that once worked. Each must stay fixed."""

import asyncio
import time

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from app import services
from app.agent.gemini import EXTRA_CONTENT
from app.agent.graph import with_unique_call_ids
from app.core.errors import AppError
from app.core.locks import shared_lock
from app.documents.extract import _markdown_blocks
from app.runtime.http_executor import _Renderer
from app.schemas import HttpToolConfig, NodeCreate, NodeSchema
from tests.agent_fakes import tool_call
from tests.agent_helpers import make_project
from tests.test_share_links import api, enter, make_link, say, shop, shop_project, signed  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


def asks(name, args, call_id):
    return AIMessage(content="", tool_calls=[tool_call(name, args, call_id)])


async def waiting(api, project):
    rows = (await api.get("/api/approvals")).json()
    return [row for row in rows if row["project_api_id"] == project]


async def approve(api, item):
    return await api.post(
        f"/api/agent/runs/{item['conversation_id']}/resume",
        json={"approved": True, "approval_id": item["approval"]["approval_id"]},
    )


async def test_identity_in_the_address_is_kept_and_cannot_be_overridden(api, engine, shop, scripted_model):
    project = await make_project("sec-query", engine_mode="graph")
    await services.create_node(
        NodeCreate(
            project_api_id=project, name="list_items", description="List items.",
            node_schema=NodeSchema(inputs={"status": "string", "user_id": "string"}), runtime="http",
            http_config=HttpToolConfig(method="GET", url=shop.url + "/list?user_id={{user.id}}"),
        )
    )
    link, secret = await make_link(api, project, access="signed")
    asha = await enter(api, link, signed(secret, "asha"))
    shop.requests.clear()
    scripted_model(
        [asks("list_items", {"status": "open", "user_id": "ravi"}, "q1"), AIMessage(content="Here are your items.")]
    )
    await say(api, asha, "my items")
    query = httpx.URL("http://x" + shop.requests[0]["path"]).params
    assert query.get_list("user_id") == ["asha"] and query["status"] == "open"


async def test_a_message_during_an_approved_action_does_not_repeat_it(api, engine, scripted_model, monkeypatch):
    from app.agent import service as agent

    ran, started = [], asyncio.Event()

    async def pay(amount: float):
        ran.append(amount)
        started.set()
        await asyncio.sleep(0.7)
        return "paid"

    async def fake_mcp(project):
        tool = StructuredTool.from_function(
            coroutine=pay, name="pay", description="Pay.",
            metadata={"requires_approval": True, "source": "mcp:bank"},
        )
        return {"bank": [tool]}

    monkeypatch.setattr(agent, "load_mcp_tools", fake_mcp)
    project = await make_project("sec-race", engine_mode="graph")
    link, _ = await make_link(api, project)
    visitor = await enter(api, link)
    scripted_model([asks("pay", {"amount": 5}, "p1"), AIMessage(content="The payment of 5 is complete.")])
    assert (await say(api, visitor, "pay 5")).json()["status"] == "awaiting_approval"
    decision = asyncio.create_task(approve(api, (await waiting(api, project))[0]))
    await asyncio.wait_for(started.wait(), 10)
    early = await say(api, visitor, "is it done?")
    assert early.status_code == 409 and early.json()["error"]["code"] == "still_answering"
    assert (await decision).status_code == 200
    assert ran == [5]


async def test_a_second_action_with_a_reused_call_id_is_really_sent(api, engine, shop, scripted_model):
    project = await shop_project(shop, "sec-ids")
    link, secret = await make_link(api, project, access="signed")
    asha = await enter(api, link, signed(secret, "asha"))
    shop.requests.clear()
    scripted_model(
        [
            asks("refund_order", {"amount": 40}, "call_0"), AIMessage(content="The refund of 40 was sent."),
            asks("refund_order", {"amount": 7}, "call_0"), AIMessage(content="The refund of 7 was sent."),
        ]
    )
    for amount in (40, 7):
        await say(api, asha, f"refund {amount}")
        assert (await approve(api, (await waiting(api, project))[0])).status_code == 200
    assert [r["body"]["amount"] for r in shop.requests] == [40, 7]


async def test_renamed_calls_keep_their_gemini_signature():
    earlier = asks("add", {}, "c0")
    reply = asks("add", {}, "c0")
    reply.additional_kwargs[EXTRA_CONTENT] = {"c0": {"google": {"thought_signature": "s"}}}
    renamed = with_unique_call_ids(reply, [earlier])
    new_id = renamed.tool_calls[0]["id"]
    assert new_id != "c0" and list(renamed.additional_kwargs[EXTRA_CONTENT]) == [new_id]
    fresh = asks("add", {}, "c1")
    assert with_unique_call_ids(fresh, [earlier]) is fresh


async def test_upload_limits_hold_for_parallel_and_repeated_uploads(api, engine, shop, monkeypatch):
    from app.documents import service

    async def no_embedding(document, chunks):
        return None, None

    monkeypatch.setattr(service, "_embed_chunks", no_embedding)
    project = await shop_project(shop, "sec-uploads")
    link, _ = await make_link(api, project, allow_uploads=True, limits={"files_per_visitor": 1})
    visitor = await enter(api, link)

    async def upload(name):
        files = {"file": (f"{name}.txt", f"text of {name}".encode())}
        return await api.post("/api/public/documents", files=files, headers=visitor)

    codes = sorted([r.status_code for r in await asyncio.gather(*[upload(i) for i in range(6)])])
    assert codes == [200] + [429] * 5
    accepted = 1
    for i in range(6):
        for doc in (await api.get("/api/public/documents", headers=visitor)).json():
            await api.delete(f"/api/public/documents/{doc['document_id']}", headers=visitor)
        accepted += (await upload(f"again{i}")).status_code == 200
    assert accepted == 3  # three times the number of files a visitor may keep


async def test_visitors_never_see_a_raw_tool_error(api, engine, shop, scripted_model):
    project = await make_project("sec-leak", engine_mode="graph")
    await services.create_node(
        NodeCreate(
            project_api_id=project, name="stock_lookup", description="Stock.",
            node_schema=NodeSchema(inputs={"q": "string"}), runtime="http",
            http_config=HttpToolConfig(
                method="GET", url=shop.url + "/orders", headers={"X-Key": "{{env:SHOP_SECRET_NAME}}"}
            ),
        )
    )
    link, _ = await make_link(api, project)
    scripted_model([asks("stock_lookup", {"q": "a"}, "z1"), AIMessage(content="")])
    reply = await say(api, await enter(api, link), "stock?")
    assert "SHOP_SECRET_NAME" not in reply.text and "stock_lookup" not in reply.text
    assert reply.json()["messages"][-1]["content"] == "I could not complete that request."


async def test_admin_can_remove_visitor_files_and_a_deleted_link_leaves_no_identity(api, engine, shop):
    project = await shop_project(shop, "sec-delete")
    link, secret = await make_link(api, project, access="signed", allow_uploads=True)
    asha = await enter(api, link, signed(secret, "asha"))
    for name in ("one", "two"):
        sent = await api.post(
            "/api/public/documents", files={"file": (f"{name}.txt", f"private {name}".encode())}, headers=asha
        )
        assert sent.status_code == 200, sent.text
    listed = (await api.get(f"/api/projects/{project}/documents")).json()
    assert [d["uploaded_by_visitor"] for d in listed] == [True, True]
    removed = await api.delete(f"/api/projects/{project}/documents/{listed[0]['document_id']}")
    assert removed.status_code == 200, removed.text

    assert (await api.delete(f"/api/links/{link['link_id']}")).status_code == 200
    for name in ("documents", "document_chunks", "visitors", "chat_links"):
        assert engine[name].count_documents({"project_api_id": project}) == 0, name


async def test_a_long_heading_line_does_not_freeze_the_server():
    started = time.perf_counter()
    blocks = list(_markdown_blocks("# x" + " " * 200_000 + "y\n## Title ##\ntext"))
    assert time.perf_counter() - started < 1
    assert [b.text for b in blocks if b.is_heading][-1] == "Title"


async def test_engine_secrets_are_blocked_in_any_letter_case(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "top-secret")
    render = _Renderer({}, None)
    assert "top-secret" not in render.text("{{env:jwt_secret_key}} {{env:JWT_SECRET_KEY}}")


async def test_a_lock_is_exclusive_and_ends_with_its_holder(engine):
    options = {"message": "busy", "code": "busy"}
    async with shared_lock("t", **options):
        with pytest.raises(AppError):
            async with shared_lock("t", **options):
                pass
    async with shared_lock("t", **options):
        pass
    # A process that died leaves a lock behind that has run out.
    from datetime import datetime, timedelta

    engine["engine_locks"].insert_one({"_id": "dead", "holder": "x", "until": datetime.utcnow() - timedelta(seconds=1)})
    async with shared_lock("dead", **options):
        pass


async def test_a_reload_during_an_answer_shows_that_work_goes_on(api, engine, shop, scripted_model, monkeypatch):
    from app.agent import service as agent

    project = await shop_project(shop, "sec-reload")
    link, _ = await make_link(api, project)
    visitor = await enter(api, link)
    scripted_model([AIMessage(content="Hello, how can I help you today?")])
    entered, go_on, invoke = asyncio.Event(), asyncio.Event(), agent._invoke

    async def slow_invoke(*args):
        entered.set()
        await go_on.wait()
        return await invoke(*args)

    monkeypatch.setattr(agent, "_invoke", slow_invoke)
    sending = asyncio.create_task(say(api, visitor, "hi"))
    await asyncio.wait_for(entered.wait(), 10)
    assert (await api.get("/api/public/chat", headers=visitor)).json()["status"] == "working"
    go_on.set()
    assert (await sending).json()["status"] == "idle"
