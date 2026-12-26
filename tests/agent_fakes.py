"""Scripted chat model for graph-mode tests.

It is a real LangChain ``BaseChatModel`` subclass, so LangGraph, ``bind_tools``
and ``ToolNode`` all run for real; only the model's replies are scripted.
"""

from typing import Any, Dict, List, Optional, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


def tool_call(name: str, args: Dict[str, Any], call_id: Optional[str] = None) -> Dict[str, Any]:
    return {"name": name, "args": args, "id": call_id or f"call_{name}", "type": "tool_call"}


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted AI messages in order, recording what it was sent."""

    script: List[AIMessage] = Field(default_factory=list)
    # Shared mutable record across bind_tools copies.
    log: Dict[str, List[Any]] = Field(default_factory=lambda: {"calls": [], "bound_tools": []})
    bound_tool_names: List[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        names = [getattr(tool, "name", None) or getattr(tool, "__name__", str(tool)) for tool in tools]
        self.log["bound_tools"].append(names)
        # Same script and log objects, so every bound copy consumes one queue.
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(self, messages: List[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if not self.script:
            raise AssertionError("ScriptedChatModel ran out of scripted replies")
        reply = self.script.pop(0)
        self.log["calls"].append(
            {"bound_tools": list(self.bound_tool_names), "messages": list(messages), "reply": reply}
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])
