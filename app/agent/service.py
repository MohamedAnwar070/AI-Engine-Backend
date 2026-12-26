"""Graph-mode chat service: builds the project's graph and runs one turn.

The graph is rebuilt for every request from the project's stored
configuration. Continuity between requests does not live in the Python
object: it lives in the checkpointer, keyed by ``thread_id`` (the
conversation id). That is why a paused run can be resumed by a later
request, by another worker, or after a restart.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.agent import models as agent_models
from app.agent.checkpoint import get_checkpointer
from app.agent.graph import build_agent_graph
from app.agent.mcp_client import load_mcp_tools
from app.agent.state import turn_input
from app.agent.supervisor import RESERVED_NODE_NAMES, AgentSpec, build_supervisor_graph
from app.agent.tools import nodes_to_tools
from app.auth import Principal, write_governance_audit
from app.config import Config
from app.core.errors import AppError, BadRequestError, NotFoundError
from app.core.logging import get_logger
from app.schemas import (
    AgentCheckpointSummary,
    AgentRunStateResponse,
    ChatRequest,
    ChatResponse,
    McpToolInfo,
)

logger = get_logger(__name__)

# Upper bound on graph super-steps per invocation (LangGraph's own guard,
# independent of the per-agent model-turn limit).
RECURSION_LIMIT = 80


def _thread_config(conversation_id: str) -> Dict[str, Any]:
    return {"configurable": {"thread_id": conversation_id}, "recursion_limit": RECURSION_LIMIT}


async def _invoke(graph: CompiledStateGraph, graph_input: Any, config: Dict[str, Any]) -> Dict[str, Any]:
    """Run the graph, turning LLM provider failures into clear API errors.

    The provider's own text is not returned to the caller, because it can
    quote parts of the key. The run stays recoverable from its checkpoint.
    """
    import openai

    try:
        return await graph.ainvoke(graph_input, config)
    except openai.AuthenticationError as exc:
        code, message = "llm_provider_auth_failed", (
            "The LLM provider rejected the API key (expired or invalid). "
            "Update it on the LLM Providers page."
        )
        cause: Exception = exc
    except openai.RateLimitError as exc:
        code, message = "llm_provider_rate_limited", (
            "The LLM provider's rate limit or quota was reached. Try again later."
        )
        cause = exc
    except openai.APIConnectionError as exc:  # includes timeouts
        code, message = "llm_provider_unreachable", (
            "The LLM provider could not be reached or timed out."
        )
        cause = exc
    except openai.APIStatusError as exc:
        code, message = "llm_provider_error", (
            f"The LLM provider returned an error (HTTP {exc.status_code})."
        )
        cause = exc
    logger.warning(
        "LLM provider call failed in graph mode",
        extra={"event": "agent_llm_provider_failed", "error_code": code},
    )
    raise AppError(message, code=code, status_code=502) from cause


def _dedupe_tool_names(tools: List[BaseTool], taken: set) -> List[BaseTool]:
    """Prefix an MCP tool whose name collides with an existing tool."""
    for tool in tools:
        if tool.name in taken:
            source = str((tool.metadata or {}).get("source", "mcp")).replace("mcp:", "")
            tool.name = f"{source}__{tool.name}"
        taken.add(tool.name)
    return tools


async def build_project_graph(
    project: Dict[str, Any],
    nodes: List[Dict[str, Any]],
    conversation_id: Optional[str],
    *,
    checkpointer: Optional[BaseCheckpointSaver],
) -> CompiledStateGraph:
    """Compile the LangGraph for a project: one agent, or a supervisor team."""
    project_api_id = project["project_api_id"]
    node_tools = nodes_to_tools(
        nodes, project_api_id=project_api_id, conversation_id=conversation_id
    )
    node_tools_by_name = {tool.name: tool for tool in node_tools}
    mcp_tools = await load_mcp_tools(project)
    taken = set(node_tools_by_name)
    for server_tools in mcp_tools.values():
        _dedupe_tool_names(server_tools, taken)
    models = await agent_models.build_chat_models(project)
    base_prompt = project.get("llm_prompt") or "You are a helpful assistant."
    servers = {server["name"]: server for server in project.get("mcp_servers") or []}

    agents_config = project.get("agents") or []
    if not agents_config:
        tools: List[BaseTool] = list(node_tools)
        for server_tools in mcp_tools.values():
            tools.extend(server_tools)
        return build_agent_graph(
            models=models,
            tools=tools,
            system_prompt=base_prompt,
            agent_name="agent",
            max_steps=Config.AGENT_MAX_STEPS,
            history_messages=Config.AGENT_HISTORY_MESSAGES,
            checkpointer=checkpointer,
        )

    specs: List[AgentSpec] = []
    for agent in agents_config:
        if agent["name"] in RESERVED_NODE_NAMES:
            raise BadRequestError(
                f"Agent name '{agent['name']}' is reserved", code="agent_name_reserved"
            )
        missing = [name for name in agent.get("node_names") or [] if name not in node_tools_by_name]
        if missing:
            raise BadRequestError(
                f"Agent '{agent['name']}' references unknown nodes: {', '.join(missing)}",
                code="agent_unknown_node",
            )
        agent_tools: List[BaseTool] = [
            node_tools_by_name[name] for name in agent.get("node_names") or []
        ]
        for server_name, server_tools in mcp_tools.items():
            allowed = servers.get(server_name, {}).get("agent_names") or []
            if not allowed or agent["name"] in allowed:
                agent_tools.extend(server_tools)
        specs.append(
            AgentSpec(
                name=agent["name"],
                description=agent.get("description") or agent["name"],
                system_prompt=agent.get("system_prompt") or "",
                tools=agent_tools,
            )
        )
    return build_supervisor_graph(
        models=models,
        agents=specs,
        base_prompt=base_prompt,
        max_steps=Config.AGENT_MAX_STEPS,
        max_handoffs=Config.AGENT_MAX_HANDOFFS,
        history_messages=Config.AGENT_HISTORY_MESSAGES,
        checkpointer=checkpointer,
    )


async def _resolve_conversation(chat_request: ChatRequest) -> Dict[str, Any]:
    from app.database import conversations_collection
    from app.services import create_conversation

    conversation: Optional[Dict[str, Any]] = None
    if chat_request.conversation_id and not chat_request.force_new:
        conversation = await conversations_collection.find_one(
            {
                "conversation_id": chat_request.conversation_id,
                "project_api_id": chat_request.project_api_id,
            }
        )
    # Recovery by session only: never fall back to another session's thread.
    if not conversation and not chat_request.force_new and chat_request.session_id:
        latest = (
            await conversations_collection.find(
                {
                    "project_api_id": chat_request.project_api_id,
                    "session_id": chat_request.session_id,
                }
            )
            .sort("created_at", -1)
            .limit(1)
            .to_list(length=1)
        )
        conversation = latest[0] if latest else None
    if not conversation:
        conversation = await create_conversation(
            chat_request.project_api_id, session_id=chat_request.session_id
        )
    conversation.setdefault("messages", [])
    return conversation


def _pending_interrupt(snapshot: Any) -> Optional[Dict[str, Any]]:
    for item in getattr(snapshot, "interrupts", None) or ():
        value = getattr(item, "value", None)
        if isinstance(value, dict):
            return value
    for task in getattr(snapshot, "tasks", None) or ():
        for item in getattr(task, "interrupts", None) or ():
            value = getattr(item, "value", None)
            if isinstance(value, dict):
                return value
    return None


def _approval_text(pending: Dict[str, Any]) -> str:
    calls = ", ".join(
        f"{call.get('name')}({', '.join(f'{k}={v!r}' for k, v in (call.get('args') or {}).items())})"
        for call in pending.get("tool_calls") or []
    )
    return f"Approval required before running: {calls}"


async def _append_message(conversation: Dict[str, Any], message: Dict[str, Any]) -> None:
    from app.database import conversations_collection
    from app.services import utc_now

    conversation["messages"].append(message)
    # $push appends one message; it cannot overwrite a concurrent turn's messages.
    await conversations_collection.update_one(
        {"conversation_id": conversation["conversation_id"]},
        {"$push": {"messages": message}, "$set": {"updated_at": utc_now()}},
    )


async def _finish_turn(
    *,
    graph: CompiledStateGraph,
    conversation: Dict[str, Any],
    project: Dict[str, Any],
    nodes: List[Dict[str, Any]],
    user_text: str,
    result: Dict[str, Any],
    debug: str,
) -> ChatResponse:
    """Turn a graph result into the API response and the stored records."""
    from app.services import _create_tool_audit, utc_now

    conversation_id = conversation["conversation_id"]
    snapshot = await graph.aget_state(_thread_config(conversation_id), subgraphs=True)
    pending = _pending_interrupt(snapshot)
    trace = list(result.get("trace") or snapshot.values.get("trace") or [])
    tool_results = list(result.get("tool_results") or snapshot.values.get("tool_results") or [])

    if pending:
        return ChatResponse(
            conversation_id=conversation_id,
            bot_response=_approval_text(pending),
            status="awaiting_approval",
            pending_approval=pending,
            agent_trace=trace,
            debug_info=f"{debug}; paused_at={','.join(snapshot.next)}",
        )

    answer = result.get("final_answer") or "I could not complete that request."
    latest = tool_results[-1] if tool_results else None
    metadata = latest.get("metadata") if latest else None
    message: Dict[str, Any] = {"role": "assistant", "content": answer, "timestamp": utc_now()}
    if latest:
        message["node_executed"] = latest.get("tool")
        message["node_result"] = latest.get("result")
        if metadata:
            message["execution_metadata"] = metadata
    await _append_message(conversation, message)

    node_doc = next((n for n in nodes if latest and n["name"] == latest.get("tool")), None)
    await _create_tool_audit(
        project_api_id=project["project_api_id"],
        user_message=user_text,
        llm_action="call_node" if latest else "chat",
        node=node_doc,
        conversation_id=conversation_id,
        fallback_used=any(item.get("event") == "grounded_answer" for item in trace),
        recovery_used=False,
        reason=f"graph_mode tools={[item.get('tool') for item in tool_results]}",
    )
    return ChatResponse(
        conversation_id=conversation_id,
        bot_response=answer,
        node_executed=latest.get("tool") if latest else None,
        node_result=latest.get("result") if latest else None,
        execution_metadata=metadata,
        status="completed",
        agent_trace=trace,
        debug_info=f"{debug}; tool_calls={len(tool_results)}",
    )


async def run_graph_chat(chat_request: ChatRequest, project: Dict[str, Any]) -> ChatResponse:
    from app.services import get_nodes_by_project_document, utc_now

    nodes = await get_nodes_by_project_document(project["project_api_id"])
    conversation = await _resolve_conversation(chat_request)
    conversation_id = conversation["conversation_id"]
    graph = await build_project_graph(
        project, nodes, conversation_id, checkpointer=get_checkpointer()
    )
    config = _thread_config(conversation_id)
    debug = f"engine=langgraph graph={graph.name}"

    snapshot = await graph.aget_state(config, subgraphs=True)
    pending = _pending_interrupt(snapshot)
    if pending:
        # A decision is outstanding; a new message must not skip past it.
        return ChatResponse(
            conversation_id=conversation_id,
            bot_response=_approval_text(pending),
            status="awaiting_approval",
            pending_approval=pending,
            agent_trace=list(snapshot.values.get("trace") or []),
            debug_info=f"{debug}; paused_at={','.join(snapshot.next)}",
        )
    if snapshot.next:
        # The previous run stopped mid-way (crash or provider error). Finish
        # it from its last checkpoint before starting a new turn.
        logger.warning(
            "Recovering unfinished graph run",
            extra={"event": "agent_run_recovered", "conversation_id": conversation_id},
        )
        await _invoke(graph, None, config)
        debug += "; recovered_previous_run=1"

    await _append_message(
        conversation,
        {"role": "user", "content": chat_request.user_message, "timestamp": utc_now()},
    )
    result = await _invoke(graph, 
        turn_input(
            HumanMessage(content=chat_request.user_message),
            project["project_api_id"],
            conversation_id,
        ),
        config,
    )
    return await _finish_turn(
        graph=graph,
        conversation=conversation,
        project=project,
        nodes=nodes,
        user_text=chat_request.user_message,
        result=result,
        debug=debug,
    )


async def _load_thread(conversation_id: str):
    from app.database import conversations_collection
    from app.services import get_nodes_by_project_document, get_project_document

    conversation = await conversations_collection.find_one({"conversation_id": conversation_id})
    if not conversation:
        raise NotFoundError(
            f"Conversation {conversation_id} not found", code="conversation_not_found"
        )
    conversation.setdefault("messages", [])
    project = await get_project_document(conversation["project_api_id"])
    if project.get("engine_mode") != "graph":
        raise BadRequestError(
            "This conversation's project is not in graph mode", code="not_graph_mode"
        )
    nodes = await get_nodes_by_project_document(project["project_api_id"])
    graph = await build_project_graph(
        project, nodes, conversation_id, checkpointer=get_checkpointer()
    )
    return conversation, project, nodes, graph


def _last_user_text(conversation: Dict[str, Any]) -> str:
    for message in reversed(conversation.get("messages") or []):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


async def resume_graph_run(
    conversation_id: str,
    *,
    approved: bool,
    reason: Optional[str] = None,
    actor: Optional[Principal] = None,
) -> ChatResponse:
    """Apply a human decision to a run paused at the approval gate."""
    conversation, project, nodes, graph = await _load_thread(conversation_id)
    config = _thread_config(conversation_id)
    snapshot = await graph.aget_state(config, subgraphs=True)
    pending = _pending_interrupt(snapshot)
    if not pending:
        raise BadRequestError(
            "This conversation has no action awaiting approval", code="no_pending_approval"
        )
    await write_governance_audit(
        "agent_tool_approved" if approved else "agent_tool_rejected",
        "conversation",
        conversation_id,
        actor,
        {
            "project_api_id": project["project_api_id"],
            "tool_calls": pending.get("tool_calls"),
            "reason": reason,
        },
    )
    # Command(resume=...) re-enters the paused node; interrupt() returns this value.
    result = await _invoke(graph, 
        Command(resume={"approved": approved, "reason": reason or ""}), config
    )
    return await _finish_turn(
        graph=graph,
        conversation=conversation,
        project=project,
        nodes=nodes,
        user_text=_last_user_text(conversation),
        result=result,
        debug=f"engine=langgraph graph={graph.name}; resumed={'approved' if approved else 'rejected'}",
    )


async def recover_graph_run(conversation_id: str) -> ChatResponse:
    """Continue a run that stopped mid-way, from its last checkpoint."""
    conversation, project, nodes, graph = await _load_thread(conversation_id)
    config = _thread_config(conversation_id)
    snapshot = await graph.aget_state(config, subgraphs=True)
    if _pending_interrupt(snapshot):
        raise BadRequestError(
            "This run is waiting for approval; use the resume endpoint", code="awaiting_approval"
        )
    if not snapshot.next:
        raise BadRequestError("This run has nothing to recover", code="nothing_to_recover")
    # Input None means: do not start a new turn, continue the saved one.
    result = await _invoke(graph, None, config)
    return await _finish_turn(
        graph=graph,
        conversation=conversation,
        project=project,
        nodes=nodes,
        user_text=_last_user_text(conversation),
        result=result,
        debug=f"engine=langgraph graph={graph.name}; recovered=1",
    )


async def get_run_state(conversation_id: str) -> AgentRunStateResponse:
    _, project, _, graph = await _load_thread(conversation_id)
    snapshot = await graph.aget_state(_thread_config(conversation_id), subgraphs=True)
    pending = _pending_interrupt(snapshot)
    values = snapshot.values or {}
    if pending:
        status = "awaiting_approval"
    elif snapshot.next:
        status = "running"
    else:
        status = "idle"
    configurable = (snapshot.config or {}).get("configurable", {})
    return AgentRunStateResponse(
        conversation_id=conversation_id,
        project_api_id=project["project_api_id"],
        status=status,
        next_nodes=list(snapshot.next or ()),
        pending_approval=pending,
        steps=int(values.get("steps") or 0),
        message_count=len(values.get("messages") or []),
        checkpoint_id=configurable.get("checkpoint_id"),
        created_at=snapshot.created_at,
    )


async def get_run_history(conversation_id: str, limit: int = 20) -> List[AgentCheckpointSummary]:
    """Checkpoints of a thread, newest first, read through the graph."""
    _, _, _, graph = await _load_thread(conversation_id)
    summaries: List[AgentCheckpointSummary] = []
    async for snapshot in graph.aget_state_history(_thread_config(conversation_id), limit=limit):
        metadata = snapshot.metadata or {}
        configurable = (snapshot.config or {}).get("configurable", {})
        summaries.append(
            AgentCheckpointSummary(
                checkpoint_id=configurable.get("checkpoint_id"),
                step=metadata.get("step"),
                source=metadata.get("source"),
                next_nodes=list(snapshot.next or ()),
                message_count=len((snapshot.values or {}).get("messages") or []),
                created_at=snapshot.created_at,
            )
        )
    return summaries


async def describe_project_graph(project_api_id: str) -> Dict[str, Any]:
    """Structure of the project's graph: node names plus a Mermaid diagram."""
    from app.services import get_nodes_by_project_document, get_project_document

    project = await get_project_document(project_api_id)
    nodes = await get_nodes_by_project_document(project_api_id)
    graph = await build_project_graph(project, nodes, None, checkpointer=None)
    drawable = graph.get_graph(xray=True)
    return {
        "project_api_id": project_api_id,
        "engine_mode": project.get("engine_mode", "classic"),
        "graph_name": graph.name,
        "nodes": list(drawable.nodes),
        "mermaid": drawable.draw_mermaid(),
    }


async def list_project_mcp_tools(project_api_id: str) -> List[McpToolInfo]:
    from app.services import get_project_document

    project = await get_project_document(project_api_id)
    discovered = await load_mcp_tools(project)
    tools: List[McpToolInfo] = []
    for server_name, server_tools in discovered.items():
        for tool in server_tools:
            schema = tool.args_schema
            if hasattr(schema, "model_json_schema"):
                schema = schema.model_json_schema()
            tools.append(
                McpToolInfo(
                    server=server_name,
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=schema if isinstance(schema, dict) else {},
                )
            )
    return tools
