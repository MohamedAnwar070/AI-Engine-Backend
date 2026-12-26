"""Gemini 3 needs its thought_signature sent back with each tool call."""

import json

import httpx
from langchain_core.load import dumpd, load
from langchain_core.messages import HumanMessage, ToolMessage

from app.agent.gemini import GeminiChatOpenAI
from app.services_llm_providers import describe_provider_error

SIGNATURE = {"google": {"thought_signature": "sig-abc"}}


def completion(message):
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", **message}}],
    }


async def test_signature_is_kept_and_sent_back_with_its_tool_call():
    sent = []
    call = {"id": "c1", "type": "function", "function": {"name": "add", "arguments": "{}"}, "extra_content": SIGNATURE}
    replies = [completion({"content": None, "tool_calls": [call]}), completion({"content": "done"})]

    def handler(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=replies.pop(0))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = GeminiChatOpenAI(model="m", api_key="k", base_url="http://gemini.test", http_async_client=client)
        first = await model.ainvoke([HumanMessage("add")])
        # A paused run is reloaded from storage, so the signature must survive that.
        restored = load(dumpd(first), allowed_objects="core")
        answer = await model.ainvoke([HumanMessage("add"), restored, ToolMessage("42", tool_call_id="c1")])

    assert answer.content == "done"
    assert sent[1]["messages"][1]["tool_calls"][0]["extra_content"] == SIGNATURE


def test_provider_error_shows_googles_message_without_the_key():
    request = httpx.Request("POST", "http://gemini.test")
    exc = Exception("Error code: 404")
    exc.response = httpx.Response(
        404, request=request, json=[{"error": {"code": 404, "message": "Model gone. key=secret-key"}}]
    )
    assert describe_provider_error(exc, "secret-key") == "Model gone. key=[key] (HTTP 404)"
    assert describe_provider_error(ValueError("plain")) == "plain"
