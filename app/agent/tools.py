"""Expose Perfect Engine nodes as LangChain tools.

Each stored node becomes a ``StructuredTool`` whose argument schema is built
from the node's declared inputs. Calling the tool runs the node through the
engine's existing execution path (``execute_named_node``), so the result
cache, retries, execution history and all three runtimes are reused.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Dict, List, Optional, Tuple, Type

from langchain_core.tools import BaseTool, InjectedToolCallId, StructuredTool
from pydantic import BaseModel, Field, create_model

_TYPE_MAP: Dict[str, Any] = {
    "string": str,
    "number": float,
    "integer": int,
    "boolean": bool,
    "array": List[Any],
    "object": Dict[str, Any],
}

# Metadata key marking a tool that needs a human decision before it runs.
REQUIRES_APPROVAL = "requires_approval"
TOOL_SOURCE = "source"
_CALL_ID = "engine_tool_call_id"


def build_args_schema(node: Dict[str, Any]) -> Type[BaseModel]:
    """Pydantic model for a node's inputs, used as the tool's JSON schema."""
    schema = node.get("node_schema") or {}
    descriptions = schema.get("descriptions") or {}
    optional = set(schema.get("optional") or [])
    fields: Dict[str, Any] = {}
    for name, declared in (schema.get("inputs") or {}).items():
        python_type = _TYPE_MAP.get(str(declared).lower(), str)
        description = descriptions.get(name) or f"{name} ({declared})"
        if name in optional:
            fields[name] = (Optional[python_type], Field(default=None, description=description))
        else:
            fields[name] = (python_type, Field(..., description=description))
    return create_model(f"{node['name']}Args", **fields)


def _to_text(result: Any, limit: int = 6000) -> str:
    try:
        text = json.dumps(result, ensure_ascii=False, default=str)
    except Exception:
        text = str(result)
    return text if len(text) <= limit else text[:limit] + "...(truncated)"


def node_to_tool(
    node: Dict[str, Any],
    *,
    project_api_id: str,
    conversation_id: Optional[str],
    user: Optional[Dict[str, Any]] = None,
) -> BaseTool:
    node_name = node["name"]
    # LangGraph fills this in itself and hides it from the model. It names this
    # one request, so a repeated run cannot perform the same action twice.
    args_schema = create_model(
        f"{node_name}Call",
        __base__=build_args_schema(node),
        **{_CALL_ID: (Annotated[str, InjectedToolCallId], Field(...))},
    )

    async def _run(**kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        # Imported here: app.services imports this package lazily.
        from app.services import execute_named_node

        call_id = kwargs.pop(_CALL_ID, None)
        response = await execute_named_node(
            project_api_id,
            node_name,
            {key: value for key, value in kwargs.items() if value is not None},
            source="chat",
            conversation_id=conversation_id,
            user=user,
            action_id=call_id,
        )
        artifact = {
            "node_name": node_name,
            "result": response.result,
            "metadata": response.metadata.model_dump(mode="json"),
        }
        # (content for the model, artifact kept on the ToolMessage)
        return _to_text(response.result), artifact

    return StructuredTool.from_function(
        coroutine=_run,
        name=node_name,
        description=(node.get("description") or node_name)[:1000],
        args_schema=args_schema,
        response_format="content_and_artifact",
        metadata={
            REQUIRES_APPROVAL: bool(node.get("requires_approval", False)),
            TOOL_SOURCE: "node",
        },
    )


def nodes_to_tools(
    nodes: List[Dict[str, Any]],
    *,
    project_api_id: str,
    conversation_id: Optional[str],
    user: Optional[Dict[str, Any]] = None,
) -> List[BaseTool]:
    return [
        node_to_tool(
            node, project_api_id=project_api_id, conversation_id=conversation_id, user=user
        )
        for node in nodes
    ]


def tool_requires_approval(tool: BaseTool) -> bool:
    return bool((tool.metadata or {}).get(REQUIRES_APPROVAL, False))
