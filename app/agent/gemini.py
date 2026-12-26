"""Gemini through its OpenAI-compatible endpoint, for graph mode.

Gemini 3 models attach a ``thought_signature`` to each tool call and reject
the next request if it is not sent back. It arrives in a non-standard
``extra_content`` field that ``ChatOpenAI`` drops, so every multi-step tool
loop would fail on its second model call. This subclass keeps the field on
the message (so it is also saved in checkpoints and survives an approval
pause) and restores it when the history is sent again.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

EXTRA_CONTENT = "tool_call_extra_content"


class GeminiChatOpenAI(ChatOpenAI):
    def _create_chat_result(self, response: Any, generation_info: Optional[Dict[str, Any]] = None) -> Any:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, data.get("choices") or []):
            calls = (choice.get("message") or {}).get("tool_calls") or []
            extra = {call["id"]: call["extra_content"] for call in calls if call.get("extra_content")}
            if extra:
                generation.message.additional_kwargs[EXTRA_CONTENT] = extra
        return result

    def _get_request_payload(self, input_: Any, *, stop: Any = None, **kwargs: Any) -> Dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        extra: Dict[str, Any] = {}
        for message in self._convert_input(input_).to_messages():
            if isinstance(message, AIMessage):
                extra.update(message.additional_kwargs.get(EXTRA_CONTENT) or {})
        for message in payload.get("messages") or []:
            for call in message.get("tool_calls") or []:
                if call.get("id") in extra:
                    call["extra_content"] = extra[call["id"]]
        return payload
