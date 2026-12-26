"""Claude, through the locally installed Claude Code program, as a chat model.

For local smoke runs only; the engine itself does not use this module. It
runs ``claude -p`` (headless mode) under your own Claude Code login and never
reads or prints credentials.

Claude Code has no switch for caller-defined native tools, so the requested
tool calls come back as JSON constrained by ``--json-schema`` and are turned
into LangChain tool calls here. That means a run with this model proves the
LangGraph workflow with a real LLM, but not the engine's own provider layer
(``ChatOpenAI``) or a provider's native tool-calling format.
"""

import glob
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from typing import Any, Dict, List, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field


def find_claude() -> str:
    """CLAUDE_CODE_PATH, then PATH, then the copy bundled with an editor extension."""
    explicit = os.environ.get("CLAUDE_CODE_PATH") or shutil.which("claude")
    if explicit:
        return explicit
    home = os.path.expanduser("~")
    found: List[str] = []
    for editor in (".antigravity-ide", ".antigravity", ".vscode"):
        found += glob.glob(
            os.path.join(home, editor, "extensions", "anthropic.claude-code-*", "resources", "native-binary", "claude*")
        )
    if not found:
        raise RuntimeError("Claude Code was not found; set CLAUDE_CODE_PATH")
    return max(found, key=os.path.getmtime)


def _render(messages: Sequence[BaseMessage]) -> str:
    lines: List[str] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            lines.append(f"[tool result for {message.name} id={message.tool_call_id}]\n{message.content}")
        elif isinstance(message, AIMessage):
            for call in message.tool_calls:
                lines.append(f"[assistant called {call['name']} id={call['id']}]\n{json.dumps(call['args'])}")
            if message.content:
                lines.append(f"[assistant]\n{message.content}")
        else:
            lines.append(f"[user]\n{message.content}")
    return "\n\n".join(lines)


class ClaudeCodeChatModel(BaseChatModel):
    model: str = "claude-opus-5-6"
    timeout_seconds: int = 120
    tool_schemas: List[Dict[str, Any]] = Field(default_factory=list)
    # Shared across bind_tools copies; one entry per real model call.
    calls: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "claude-code-headless"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ClaudeCodeChatModel":
        schemas = [convert_to_openai_tool(tool)["function"] for tool in tools]
        return self.model_copy(update={"tool_schemas": schemas})

    def _generate(self, messages: List[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        system = "\n\n".join(str(m.content) for m in messages if isinstance(m, SystemMessage))
        transcript = _render([m for m in messages if not isinstance(m, SystemMessage)])
        schema: Dict[str, Any] = {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        }
        if self.tool_schemas:
            schema["properties"]["tool_calls"] = {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "enum": [t["name"] for t in self.tool_schemas]},
                        "arguments": {"type": "string", "description": "JSON object with the arguments"},
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": False,
                },
            }
            schema["required"].append("tool_calls")
            system += (
                "\n\nTools you can call (JSON schemas):\n"
                + json.dumps(self.tool_schemas)
                + "\nTo call a tool, put it in tool_calls and leave text empty. "
                "The caller runs it and sends you the result. When no tool is needed, "
                "return an empty tool_calls list and put your answer in text."
            )
        command = [
            find_claude(), "-p",
            "--model", self.model,
            "--output-format", "json",
            "--json-schema", json.dumps(schema),
            "--system-prompt", system,
            "--tools", "",
            "--strict-mcp-config",
            "--safe-mode",
            "--no-session-persistence",
        ]
        done = subprocess.run(
            command,
            input=f"Conversation so far:\n\n{transcript}\n\nGive the next assistant turn.",
            capture_output=True, text=True, encoding="utf-8",
            timeout=self.timeout_seconds, cwd=tempfile.gettempdir(),
        )
        try:
            envelope = json.loads(done.stdout)
        except ValueError as exc:
            raise RuntimeError(f"Claude Code exited {done.returncode}: {(done.stderr or done.stdout)[:400]}") from exc
        payload = envelope.get("structured_output")
        if envelope.get("is_error") or not isinstance(payload, dict):
            raise RuntimeError(f"Claude Code returned no usable reply: {str(envelope.get('result'))[:400]}")
        tool_calls = [
            {"name": c["name"], "args": json.loads(c["arguments"] or "{}"), "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}
            for c in payload.get("tool_calls") or []
        ]
        self.calls.append(
            {"models": sorted(envelope.get("modelUsage") or {}), "ms": envelope.get("duration_ms"), "tools": [c["name"] for c in tool_calls]}
        )
        reply = AIMessage(content=payload.get("text") or "", tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=reply)])
