"""What a visitor can do. Nothing here returns tool names, results or errors."""

from __future__ import annotations

from typing import Any, Dict, Optional

from app.core.errors import AppError
from app.core.logging import get_logger
from app.database import conversations_collection
from app.schemas import ChatRequest
from app.share.links import as_utc, utc_now
from app.share.schemas import PublicChatState, PublicMessage, PublicSource
from app.share.visitors import PublicError, begin_turn, count_message, end_turn, visitor_context

logger = get_logger(__name__)

_WAITING = "This needs a quick check by our team. The answer will appear here."


async def _conversation(session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The visitor's latest conversation. The visitor id comes from their token."""
    rows = (
        await conversations_collection.find(
            {
                "project_api_id": session["link"]["project_api_id"],
                "session_id": session["visitor"]["visitor_id"],
            }
        )
        .sort("created_at", -1)
        .to_list(length=1)
    )
    return rows[0] if rows else None


def _state(conversation: Optional[Dict[str, Any]]) -> PublicChatState:
    if not conversation:
        return PublicChatState(status="idle")
    messages = [
        PublicMessage(
            role=item["role"],
            content=item["content"],
            timestamp=as_utc(item["timestamp"]),
            sources=[
                PublicSource(filename=source["filename"], page=source.get("page"))
                for source in item.get("sources") or []
            ],
        )
        for item in conversation.get("messages") or []
        if item.get("role") in {"user", "assistant"}
    ]
    if conversation.get("pending_approval"):
        status = "awaiting_approval"
        messages.append(
            PublicMessage(
                role="assistant",
                content=_WAITING,
                timestamp=as_utc(conversation["pending_approval"]["requested_at"]),
            )
        )
    elif messages and messages[-1].role == "user":
        status = "unfinished"
    else:
        status = "idle"
    return PublicChatState(status=status, messages=messages)


async def get_state(session: Dict[str, Any]) -> PublicChatState:
    state = _state(await _conversation(session))
    busy_until = as_utc(session["visitor"].get("busy_until"))
    if state.status == "unfinished" and busy_until and busy_until > utc_now():
        # Not lost: another request, such as one before a page reload, is on it.
        state.status = "working"
    return state


async def _run(session: Dict[str, Any], action) -> PublicChatState:
    visitor_id = session["visitor"]["visitor_id"]
    turn = await begin_turn(visitor_id)
    try:
        # Counted inside the lock, so a refused double click costs nothing.
        await count_message(session["link"], session["visitor"])
        await action()
    except PublicError:
        raise
    except Exception as exc:
        if getattr(exc, "code", "") == "still_answering":
            raise
        # The real reason is for the operator. A visitor gets a plain sentence.
        logger.exception(
            "Share link chat failed",
            extra={
                "event": "share_chat_failed",
                "error_code": getattr(exc, "code", type(exc).__name__),
                "project_api_id": session["link"]["project_api_id"],
            },
        )
        raise PublicError(
            "The assistant could not answer just now. Please try again.",
            code="assistant_unavailable",
            status_code=503,
        ) from exc
    finally:
        await end_turn(visitor_id, turn)
    return await get_state(session)


async def send_message(
    session: Dict[str, Any], message: str, *, new_conversation: bool
) -> PublicChatState:
    from app.agent.service import run_graph_chat
    from app.services import get_project_document

    async def action() -> None:
        project = await get_project_document(session["link"]["project_api_id"])
        if project.get("engine_mode") != "graph":
            raise AppError("Project left graph mode", code="graph_mode_required", status_code=400)
        await run_graph_chat(
            ChatRequest(
                project_api_id=project["project_api_id"],
                user_message=message,
                session_id=session["visitor"]["visitor_id"],
                force_new=new_conversation,
            ),
            project,
            visitor=visitor_context(session),
        )

    return await _run(session, action)


async def retry_message(session: Dict[str, Any]) -> PublicChatState:
    """Finish a turn that failed, from its last saved step."""
    from app.agent.service import recover_graph_run

    conversation = await _conversation(session)
    if not conversation or _state(conversation).status != "unfinished":
        return _state(conversation)
    return await _run(session, lambda: recover_graph_run(conversation["conversation_id"]))
