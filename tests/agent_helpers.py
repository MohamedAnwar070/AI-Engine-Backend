"""Builders for graph-mode integration tests (real projects and nodes in MongoDB)."""

import os
import sys
from typing import Any, Dict, List, Optional

from app import services
from app.schemas import ChatRequest, NodeCreate, NodeSchema, ProjectCreate

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

JS_ADD = """
async function executeNode(inputs) {
  return { sum: Number(inputs.a) + Number(inputs.b) };
}
"""

PY_DESCRIBE = """
def execute_node(inputs):
    value = float(inputs["value"])
    return {"description": f"The number {value:g} is {'even' if value % 2 == 0 else 'odd'}."}
"""

PY_REFUND = """
def execute_node(inputs):
    return {"refunded": True, "order_id": inputs["order_id"], "amount": float(inputs["amount"])}
"""


async def make_project(name: str, **extra: Any) -> str:
    project = await services.create_project(
        ProjectCreate(
            name=name,
            description=f"{name} (pytest)",
            llm_prompt="You are a careful assistant.",
            **extra,
        )
    )
    return project.project_api_id


async def add_node(
    project_api_id: str,
    name: str,
    description: str,
    inputs: Dict[str, str],
    code: str,
    runtime: str,
    requires_approval: bool = False,
) -> None:
    await services.create_node(
        NodeCreate(
            project_api_id=project_api_id,
            name=name,
            description=description,
            node_schema=NodeSchema(inputs=inputs, outputs={}),
            runtime=runtime,
            tool_code=code,
            requires_approval=requires_approval,
        )
    )


async def add_math_nodes(project_api_id: str) -> None:
    await add_node(project_api_id, "add_numbers", "Add two numbers a and b.", {"a": "number", "b": "number"}, JS_ADD, "javascript")
    await add_node(project_api_id, "describe_number", "Describe a number in a sentence.", {"value": "number"}, PY_DESCRIBE, "python")


async def add_refund_node(project_api_id: str) -> None:
    await add_node(
        project_api_id,
        "issue_refund",
        "Refund an order. Irreversible.",
        {"order_id": "string", "amount": "number"},
        PY_REFUND,
        "python",
        requires_approval=True,
    )


async def chat(project_api_id: str, text: str, conversation_id: Optional[str] = None, session_id: Optional[str] = None):
    return await services.build_chat_response(
        ChatRequest(
            project_api_id=project_api_id,
            user_message=text,
            conversation_id=conversation_id,
            session_id=session_id,
            force_new=conversation_id is None and session_id is None,
        )
    )


def mcp_stdio_args(project_api_id: str) -> List[str]:
    return ["-m", "app.mcp_server", "--project", project_api_id]


def mcp_server_config(name: str, project_api_id: str, **extra: Any) -> Dict[str, Any]:
    return {
        "name": name,
        "transport": "stdio",
        "command": sys.executable,
        "args": mcp_stdio_args(project_api_id),
        "cwd": BACKEND_DIR,
        # The child does not inherit our environment; point it at the test DB.
        "env": {
            "DATABASE_NAME": os.environ["DATABASE_NAME"],
            "MONGODB_URL": os.environ["MONGODB_URL"],
        },
        **extra,
    }
