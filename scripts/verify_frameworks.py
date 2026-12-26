"""Print evidence that graph mode runs on the real frameworks.

    python scripts/verify_frameworks.py

Offline: uses in-memory tools and a scripted model, no database or network.
For executed integration evidence run:  pytest -m integration
"""

import asyncio
import importlib.metadata as metadata
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("LANGSMITH_TRACING", "false")

PACKAGES = [
    "langgraph",
    "langgraph-checkpoint",
    "langgraph-checkpoint-mongodb",
    "langgraph-prebuilt",
    "langchain-core",
    "langchain-openai",
    "mcp",
    "langchain-mcp-adapters",
    "openai",
    "pydantic",
    "fastapi",
]


async def main() -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    from app.agent.graph import build_agent_graph
    from app.agent.state import turn_input
    from app.agent.supervisor import AgentSpec, build_supervisor_graph
    from tests.agent_fakes import ScriptedChatModel, tool_call

    print("== Installed versions ==")
    for name in PACKAGES:
        print(f"  {name:32s} {metadata.version(name)}")

    @tool
    def add_numbers(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b

    @tool
    def issue_refund(order_id: str) -> str:
        """Refund an order."""
        return f"refunded {order_id}"

    issue_refund.metadata = {"requires_approval": True}

    model = ScriptedChatModel(
        script=[
            AIMessage(content="", tool_calls=[tool_call("add_numbers", {"a": 2, "b": 3})]),
            AIMessage(content="", tool_calls=[tool_call("issue_refund", {"order_id": "A-1"})]),
            AIMessage(content="Added 2 and 3 to get 5, then refunded order A-1 after approval."),
        ]
    )
    graph = build_agent_graph(
        models=[model], tools=[add_numbers, issue_refund], system_prompt="demo", checkpointer=InMemorySaver()
    )
    print("\n== Compiled graph ==")
    print(f"  type: {type(graph).__module__}.{type(graph).__name__}")
    print(f"  nodes: {sorted(graph.nodes)}")
    print("\n== Single-agent graph (Mermaid) ==")
    print(graph.get_graph().draw_mermaid())

    config = {"configurable": {"thread_id": "verify"}}
    result = await graph.ainvoke(turn_input(HumanMessage(content="add then refund"), "demo", "verify"), config)
    paused = (await graph.aget_state(config)).next
    print("== Run ==")
    print(f"  paused at: {paused}  interrupt: {result['__interrupt__'][0].value}")
    result = await graph.ainvoke(Command(resume={"approved": True}), config)
    print(f"  final answer: {result['final_answer']}")
    for item in result["trace"]:
        print(f"    {item['node']:14s} {item['event']}")

    supervisor = build_supervisor_graph(
        models=[ScriptedChatModel(script=[])],
        agents=[
            AgentSpec("calculator", "Does arithmetic.", "", [add_numbers]),
            AgentSpec("billing", "Handles refunds.", "", [issue_refund]),
        ],
        base_prompt="demo",
    )
    print("\n== Supervisor graph with specialist subgraphs (Mermaid) ==")
    print(supervisor.get_graph(xray=True).draw_mermaid())


if __name__ == "__main__":
    asyncio.run(main())
