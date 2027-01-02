"""Admin endpoints that once failed or leaked, checked through the HTTP API."""

import httpx
import pytest
import pytest_asyncio

from app import services
from app.config import Config
from app.schemas import SECRET_MASK, HttpToolConfig, NodeCreate, NodeSchema
from tests.agent_helpers import add_math_nodes, make_project

pytestmark = [pytest.mark.integration, pytest.mark.asyncio(loop_scope="session")]


@pytest_asyncio.fixture(loop_scope="session")
async def api(engine, monkeypatch):
    from app.main import app

    monkeypatch.setattr(Config, "AUTH_ENABLED", False)
    monkeypatch.setattr(Config, "RATE_LIMIT_ENABLED", False)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://engine.test") as client:
        yield client


async def test_tool_versions_and_simulation_work_for_http_tools(api):
    project = await make_project("Versions", engine_mode="graph")
    node = await services.create_node(
        NodeCreate(
            project_api_id=project,
            name="get_status",
            description="Read the status.",
            node_schema=NodeSchema(inputs={}),
            runtime="http",
            http_config=HttpToolConfig(method="GET", url="https://api.example.test/status"),
            requires_approval=True,
        )
    )
    versions = await api.get(f"/api/nodes/{node.node_id}/versions")
    assert versions.status_code == 200, versions.text
    assert versions.json()[0]["runtime"] == "http"
    assert versions.json()[0]["requires_approval"] is True

    simulated = await api.get(f"/api/projects/{project}/simulate")
    assert simulated.status_code == 200, simulated.text
    assert not [i for i in simulated.json()["issues"] if "code" in i["message"].lower()]


async def test_a_queued_test_run_can_be_read(api, engine):
    project = await make_project("Queued run")
    queued = await api.post(
        f"/api/projects/{project}/test",
        json={"test_messages": ["hello"], "execution_mode": "async"},
    )
    assert queued.status_code == 200, queued.text
    run = await api.get(f"/api/test-runs/{queued.json()['test_run_id']}")
    assert run.status_code == 200, run.text
    assert "request" not in run.json() and "worker_name" not in run.json()


async def test_deleting_a_project_removes_only_its_own_data(api, engine):
    doomed, kept = await make_project("Doomed", engine_mode="graph"), await make_project("Kept", engine_mode="graph")
    for project in (doomed, kept):
        await add_math_nodes(project)
        assert (await api.post(f"/api/projects/{project}/links", json={"name": "L"})).status_code == 200
        for name in ("visitors", "documents", "document_chunks", "conversations"):
            await services.db[name].insert_one(
                {"project_api_id": project, "conversation_id": f"c-{project}",
                 "document_id": f"d-{project}", "visitor_id": f"v-{project}", "chunk_id": f"k-{project}"}
            )
        await services.db[Config.AGENT_CHECKPOINT_COLLECTION].insert_one({"thread_id": f"c-{project}"})

    assert (await api.delete(f"/api/projects/{doomed}")).status_code == 200
    left = {n: engine[n].count_documents({"project_api_id": doomed}) for n in engine.list_collection_names()}
    assert not any(left.values()), left
    checkpoints = engine[Config.AGENT_CHECKPOINT_COLLECTION]
    assert checkpoints.count_documents({"thread_id": f"c-{doomed}"}) == 0
    assert checkpoints.count_documents({"thread_id": f"c-{kept}"}) == 1
    assert engine["nodes"].count_documents({"project_api_id": kept}) == 2
    assert engine["chat_links"].count_documents({"project_api_id": kept}) == 1
    assert (await api.delete(f"/api/projects/{doomed}")).status_code == 404


async def test_mcp_secrets_are_hidden_and_kept_only_for_the_same_address(api, engine):
    server = {"name": "crm", "transport": "streamable_http", "url": "https://crm.example.test/mcp",
              "headers": {"Authorization": "Bearer very-secret"}}
    body = {"name": "Masked", "description": "Masked", "llm_prompt": "Be careful.",
            "engine_mode": "graph", "mcp_servers": [server]}
    created = await api.post("/api/projects", json=body)
    assert created.status_code == 200, created.text
    assert "very-secret" not in created.text
    project = created.json()["project_api_id"]
    shown = (await api.get(f"/api/projects/{project}")).json()["mcp_servers"]
    assert shown[0]["headers"] == {"Authorization": SECRET_MASK}

    saved = await api.put(f"/api/projects/{project}", json={**body, "mcp_servers": shown})
    assert saved.status_code == 200, saved.text
    stored = engine["projects"].find_one({"project_api_id": project})["mcp_servers"][0]
    assert stored["headers"]["Authorization"] == "Bearer very-secret"

    moved = [{**shown[0], "url": "https://evil.example.test/mcp"}]
    refused = await api.put(f"/api/projects/{project}", json={**body, "mcp_servers": moved})
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "mcp_secret_required"


async def test_a_provider_key_is_reused_only_for_the_same_address(api, engine):
    base = {"provider": "custom", "model": "m1", "base_url": "https://llm.example.test/v1"}
    first = await api.post("/api/llm-providers", json={**base, "name": "One", "api_key": "sk-secret-1"})
    assert first.status_code in {200, 201}, first.text
    source = first.json()["provider_id"]
    second = await api.post(
        "/api/llm-providers", json={**base, "name": "Two", "model": "m2", "copy_key_from": source}
    )
    assert second.status_code in {200, 201}, second.text
    assert "sk-secret-1" not in second.text
    docs = [engine["llm_providers"].find_one({"provider_id": p}) for p in (source, second.json()["provider_id"])]
    assert docs[0]["api_key_encrypted"] and docs[0]["api_key_encrypted"] == docs[1]["api_key_encrypted"]
    elsewhere = await api.post(
        "/api/llm-providers",
        json={**base, "name": "Three", "base_url": "https://evil.example.test/v1", "copy_key_from": source},
    )
    assert 400 <= elsewhere.status_code < 500, elsewhere.text
