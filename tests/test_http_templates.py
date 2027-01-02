"""Placeholders in HTTP tools: what may be filled in, by whom, and how."""

import pytest

from app.core.errors import BadRequestError
from app.runtime import http_executor
from app.runtime.http_executor import execute_http_tool, user_fields_used


@pytest.fixture
def sent(monkeypatch):
    calls = []

    class Response:
        status_code, is_success, is_redirect = 200, True, False
        headers = {"content-type": "application/json"}

        def json(self):
            return {"ok": True}

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def request(self, method, url, **kwargs):
            calls.append({"method": method, "url": url, **kwargs})
            return Response()

    monkeypatch.setattr(http_executor.httpx, "AsyncClient", Client)
    return calls


async def run(config, inputs, **kwargs):
    return await execute_http_tool(config, inputs, timeout_ms=1000, **kwargs)


async def test_a_user_cannot_smuggle_in_a_secret_or_an_identity(sent, monkeypatch):
    monkeypatch.setenv("SHOP_KEY", "top-secret")
    config = {
        "method": "POST",
        "url": "http://shop.test/notes",
        "headers": {"X-Note": "{{note}}"},
        "body_template": {"note": "{{note}}", "also": "{{other}}"},
    }
    typed = "{{env:SHOP_KEY}} {{user.token}} {{other}}"
    await run(config, {"note": typed, "other": "x"}, user={"id": "7", "token": "private"})

    assert sent[0]["json"]["note"] == typed
    assert sent[0]["headers"]["X-Note"] == typed
    assert "top-secret" not in str(sent) and "private" not in str(sent)


async def test_raw_inputs_as_body_are_not_treated_as_templates(sent, monkeypatch):
    monkeypatch.setenv("SHOP_KEY", "top-secret")
    await run({"method": "POST", "url": "http://shop.test"}, {"note": "{{env:SHOP_KEY}}"})
    assert sent[0]["json"] == {"note": "{{env:SHOP_KEY}}"}


async def test_identity_comes_from_the_server_and_ignores_model_input(sent):
    config = {
        "method": "GET",
        "url": "http://shop.test/users/{{user.id}}/orders",
        "headers": {"Authorization": "Bearer {{user.token}}"},
        "query_template": {"status": "{{status}}"},
    }
    await run(config, {"status": "open", "user.id": "999", "id": "999"}, user={"id": "7", "token": "t7"})

    assert sent[0]["url"] == "http://shop.test/users/7/orders"
    assert sent[0]["headers"]["Authorization"] == "Bearer t7"
    assert sent[0]["params"] == {"status": "open"}
    assert user_fields_used(config) == {"id", "token"}


async def test_tool_that_needs_a_user_is_refused_without_one(sent):
    with pytest.raises(BadRequestError) as error:
        await run({"method": "GET", "url": "http://shop.test/{{user.id}}"}, {})
    assert error.value.code == "user_identity_required" and sent == []


async def test_the_engines_own_secrets_cannot_be_used(sent, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", "signing-secret")
    with pytest.raises(BadRequestError) as error:
        await run({"method": "GET", "url": "http://x.test", "headers": {"A": "{{env:JWT_SECRET_KEY}}"}}, {})
    assert error.value.code == "http_env_missing" and sent == []


@pytest.mark.parametrize("value", ["..", ".", " "])
async def test_path_values_cannot_climb_to_another_endpoint(sent, value):
    with pytest.raises(BadRequestError):
        await run({"method": "GET", "url": "http://shop.test/orders/{{id}}"}, {"id": value})
    assert sent == []


async def test_json_mode_keeps_types_and_drops_missing_optional_fields(sent):
    config = {
        "method": "POST",
        "url": "http://shop.test/refunds",
        "body_mode": "json",
        "body_template": {"amount": "{{amount}}", "urgent": "{{urgent}}", "note": "{{note}}"},
    }
    await run(config, {"amount": 40.5, "urgent": False}, idempotency_key="k1")
    assert sent[0]["json"] == {"amount": 40.5, "urgent": False}
    assert sent[0]["headers"]["Idempotency-Key"] == "k1"
