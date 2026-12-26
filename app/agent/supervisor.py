"""Supervisor graph: one router agent delegating to specialised agents.

::

    START -> supervisor -> <specialist subgraph> -> supervisor -> ... -> respond -> END

* ``supervisor`` asks the model which specialist should act next, or whether
  the request is finished. The decision comes back as a structured tool call
  (``RouteDecision``) and is applied with ``Command(goto=...)``.
* each specialist is a compiled agent graph (``graph.build_agent_graph``)
  added as a node, so it has its own tool loop, approval gate and step limit,
  and sees only its own tools.
* ``respond`` settles the final answer.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import Field, create_model

from app.agent.graph import build_agent_graph, history_window, message_text, with_user_turn_last
from app.agent.models import bind_models
from app.agent.state import EngineState, trace_event

FINISH = "FINISH"
RESERVED_NODE_NAMES = {"supervisor", "respond", FINISH}


@dataclass
class AgentSpec:
    name: str
    description: str
    system_prompt: str = ""
    tools: List[BaseTool] = field(default_factory=list)


def build_supervisor_graph(
    *,
    models: Sequence[BaseChatModel],
    agents: Sequence[AgentSpec],
    base_prompt: str,
    max_steps: int = 6,
    max_handoffs: int = 4,
    history_messages: int = 30,
    checkpointer: Optional[BaseCheckpointSaver] = None,
) -> CompiledStateGraph:
    names = [agent.name for agent in agents]
    if not names:
        raise ValueError("A supervisor graph needs at least one agent")
    clash = RESERVED_NODE_NAMES.intersection(names)
    if clash:
        raise ValueError(f"Agent names are reserved: {sorted(clash)}")

    # The routing decision is a schema the model must fill in. Binding it as a
    # tool makes the model return it as a structured tool call.
    RouteDecision = create_model(
        "RouteDecision",
        next=(
            Literal[tuple(names + [FINISH])],  # type: ignore[valid-type]
            Field(description="The specialist that should act next, or FINISH when the request is fully handled."),
        ),
        reason=(str, Field(default="", description="One short sentence explaining the choice.")),
    )
    RouteDecision.__doc__ = "Decide which specialist acts next."
    router = bind_models(models, [RouteDecision])
    plain_model = bind_models(models, [])

    roster = "\n".join(f"- {agent.name}: {agent.description}" for agent in agents)
    supervisor_prompt = (
        f"{base_prompt.strip()}\n\n"
        "You are the supervisor of a team of specialists. You do not call tools yourself.\n"
        f"Specialists:\n{roster}\n\n"
        "Call RouteDecision to choose who acts next. Choose FINISH when the last assistant "
        "message already answers the user, or when no specialist is needed."
    )

    async def supervisor_node(state: EngineState) -> Command:
        handoffs = int(state.get("handoffs") or 0)
        if handoffs >= max_handoffs:
            return Command(
                goto="respond",
                update={"trace": [trace_event("supervisor", "handoff_limit_reached", handoffs=handoffs)]},
            )
        history = with_user_turn_last(
            history_window(state.get("messages") or [], history_messages),
            "Call RouteDecision: name the specialist for what is still open in my request, or FINISH.",
        )
        response = await router.ainvoke([SystemMessage(content=supervisor_prompt), *history])
        decision: Dict[str, Any] = {}
        for call in getattr(response, "tool_calls", None) or []:
            if call["name"] == "RouteDecision":
                decision = dict(call["args"] or {})
                break
        target = decision.get("next")
        reason = str(decision.get("reason") or "")
        if target in names:
            # The routing message itself is not added to the history: it is an
            # internal decision, and an unanswered tool call would corrupt it.
            return Command(
                goto=target,
                update={
                    "active_agent": target,
                    "handoffs": handoffs + 1,
                    "steps": 0,
                    "trace": [trace_event("supervisor", "handoff", to=target, reason=reason)],
                },
            )
        update: Dict[str, Any] = {
            "active_agent": None,
            "trace": [trace_event("supervisor", "finish", reason=reason)],
        }
        direct = message_text(response)
        if handoffs == 0 and direct:
            # No specialist was needed and the model answered in plain text.
            update["messages"] = [AIMessage(content=direct)]
            update["final_answer"] = direct
        return Command(goto="respond", update=update)

    async def respond_node(state: EngineState) -> Dict[str, Any]:
        answer = state.get("final_answer")
        if answer:
            return {"trace": [trace_event("respond", "final_answer", source="specialist_or_supervisor")]}
        # Nobody produced an answer (e.g. FINISH with no text): answer directly.
        history = with_user_turn_last(
            history_window(state.get("messages") or [], history_messages),
            "Give me the final answer to my request.",
        )
        response = await plain_model.ainvoke([SystemMessage(content=base_prompt), *history])
        text = message_text(response) or "I could not complete that request."
        return {
            "messages": [AIMessage(content=text)],
            "final_answer": text,
            "trace": [trace_event("respond", "final_answer", source="direct")],
        }

    builder = StateGraph(EngineState)
    builder.add_node("supervisor", supervisor_node, destinations=tuple(names + ["respond"]))
    for agent in agents:
        specialist = build_agent_graph(
            models=models,
            tools=agent.tools,
            system_prompt=f"{base_prompt.strip()}\n\nYou are the '{agent.name}' specialist. {agent.system_prompt}".strip(),
            agent_name=agent.name,
            max_steps=max_steps,
            history_messages=history_messages,
        )
        # A compiled graph is itself a node: this is a subgraph.
        builder.add_node(agent.name, specialist)
        builder.add_edge(agent.name, "supervisor")
    builder.add_node("respond", respond_node)
    builder.add_edge(START, "supervisor")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=checkpointer, name="supervisor")
