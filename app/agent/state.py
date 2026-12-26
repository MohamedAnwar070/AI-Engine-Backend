"""Shared LangGraph state for graph-mode chats.

LangGraph state is a typed dictionary. Each node returns a *partial* update,
and LangGraph merges it into the state using the reducer attached to each
key. A key without a reducer is simply overwritten.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Any, Dict, List, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages
from typing_extensions import TypedDict


def add_or_reset(
    left: Optional[List[Dict[str, Any]]], right: Optional[List[Dict[str, Any]]]
) -> List[Dict[str, Any]]:
    """Reducer: append new items; ``None`` clears the list.

    The checkpointer keeps state for the whole conversation thread, but tool
    results and the trace are per user message. Sending ``None`` at the start
    of a turn resets them without touching the message history.

    Items carry an ``id`` and are de-duplicated on it. A specialist subgraph
    shares these keys with the supervisor graph and hands back its *whole*
    list when it finishes; without de-duplication the parent would append
    entries it already holds.
    """
    if right is None:
        return []
    merged = list(left or [])
    seen = {item.get("id") for item in merged if isinstance(item, dict) and item.get("id")}
    for item in right:
        item_id = item.get("id") if isinstance(item, dict) else None
        if item_id and item_id in seen:
            continue
        if item_id:
            seen.add(item_id)
        merged.append(item)
    return merged


def trace_event(node: str, event: str, **details: Any) -> Dict[str, Any]:
    """One trace entry: which graph node did what."""
    return {"id": uuid.uuid4().hex, "node": node, "event": event, **details}


class EngineState(TypedDict, total=False):
    # Conversation history. ``add_messages`` appends new messages and replaces
    # an existing message when the ids match.
    messages: Annotated[List[AnyMessage], add_messages]
    project_api_id: str
    conversation_id: str
    # Model turns taken by the current agent for this user message.
    steps: int
    # Supervisor -> specialist handoffs for this user message.
    handoffs: int
    # Specialist currently working (supervisor graphs only).
    active_agent: Optional[str]
    # One entry per executed tool call in this turn.
    tool_results: Annotated[List[Dict[str, Any]], add_or_reset]
    # Human-readable record of what each graph node did in this turn.
    trace: Annotated[List[Dict[str, Any]], add_or_reset]
    final_answer: Optional[str]


def turn_input(user_message: Any, project_api_id: str, conversation_id: str) -> Dict[str, Any]:
    """State update that starts a new user turn on an existing thread."""
    return {
        "messages": [user_message],
        "project_api_id": project_api_id,
        "conversation_id": conversation_id,
        "steps": 0,
        "handoffs": 0,
        "active_agent": None,
        "tool_results": None,
        "trace": None,
        "final_answer": None,
    }
