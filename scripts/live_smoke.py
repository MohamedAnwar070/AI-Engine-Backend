"""Live smoke run of graph mode against a real LLM.

    python scripts/live_smoke.py                  # the engine's configured provider(s)
    python scripts/live_smoke.py --claude-code    # Claude, via your Claude Code login

Runs two scenarios at the same time: a single agent (two tools plus a human
approval) and a supervisor with two specialists. Each creates a temporary
project in the engine's database and deletes everything it created. No keys
are printed.
"""

import argparse
import asyncio
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
os.environ.setdefault("LANGSMITH_TRACING", "false")

JS_ADD = "async function executeNode(inputs) { return { sum: Number(inputs.a) + Number(inputs.b) }; }"
PY_SAVE = """
def execute_node(inputs):
    return {"saved": True, "label": inputs["label"], "value": float(inputs["value"])}
"""
AGENTS = [
    {"name": "calculator", "description": "Does arithmetic.", "node_names": ["add_numbers"]},
    {"name": "archivist", "description": "Saves values under a label.", "node_names": ["save_result"]},
]


async def run_scenario(title: str, agents: list) -> bool:
    from app import services
    from app.agent import service as agent_service
    from app.config import Config
    from app.database import db
    from app.schemas import ChatRequest, NodeCreate, NodeSchema, ProjectCreate

    project_id = None
    out = [f"\n===== {title} ====="]
    try:
        project = await services.create_project(
            ProjectCreate(
                name=f"langgraph-live-smoke {title} (temporary)",
                description="Temporary project created by scripts/live_smoke.py",
                llm_prompt="You are a precise assistant. Use the tools for every calculation and for saving. Do one tool call at a time.",
                engine_mode="graph",
                agents=agents,
            )
        )
        project_id = project.project_api_id
        await services.create_node(NodeCreate(
            project_api_id=project_id, name="add_numbers",
            description="Add two numbers a and b and return their sum.",
            node_schema=NodeSchema(inputs={"a": "number", "b": "number"}, outputs={}),
            runtime="javascript", tool_code=JS_ADD,
        ))
        await services.create_node(NodeCreate(
            project_api_id=project_id, name="save_result",
            description="Save a numeric value under a text label.",
            node_schema=NodeSchema(inputs={"label": "string", "value": "number"}, outputs={}),
            runtime="python", tool_code=PY_SAVE, requires_approval=True,
        ))
        response = await services.build_chat_response(ChatRequest(
            project_api_id=project_id, force_new=True,
            user_message="Add 17 and 25 with the tool, then save the sum under the label 'total'.",
        ))
        pauses = 0
        while response.status == "awaiting_approval" and pauses < 3:
            pauses += 1
            calls = [(c["name"], c["args"]) for c in response.pending_approval["tool_calls"]]
            ran = await db["node_executions"].count_documents({"project_api_id": project_id, "node_name": "save_result"})
            out.append(f"PAUSED for approval: {calls} (save_result runs so far: {ran}) -> approving")
            response = await agent_service.resume_graph_run(response.conversation_id, approved=True)
        out.append(f"status: {response.status} | {response.debug_info}")
        out.append(f"answer: {response.bot_response}")
        for item in response.agent_trace:
            out.append(f"  {item['node']:14s} {item['event']:22s} {item.get('to') or item.get('tools') or ''}")
        executed = [
            (d["node_name"], d["metadata"]["status"], d["result"])
            async for d in db["node_executions"].find({"project_api_id": project_id}).sort("created_at", 1)
        ]
        out.append(f"node executions: {executed}")
        saved = await db[Config.AGENT_CHECKPOINT_COLLECTION].count_documents({"thread_id": response.conversation_id})
        out.append(f"checkpoints in MongoDB: {saved}")
        ok = (
            response.status == "completed" and pauses == 1
            and [name for name, _, _ in executed] == ["add_numbers", "save_result"]
            and float(executed[1][2]["value"]) == 42
        )
    except Exception as exc:
        out.append(f"ERROR: {type(exc).__name__}: {exc}")
        ok = False
    finally:
        if project_id:
            # Found by project, so a run that failed early is cleaned up too.
            threads = await db["conversations"].distinct("conversation_id", {"project_api_id": project_id})
            for name in (Config.AGENT_CHECKPOINT_COLLECTION, Config.AGENT_CHECKPOINT_WRITES_COLLECTION):
                await db[name].delete_many({"thread_id": {"$in": threads}})
            # Approvals of this run only: the audit is keyed by its conversation.
            await db["governance_audits"].delete_many({"resource_id": {"$in": threads}})
            for name in ("nodes", "node_versions", "node_executions", "tool_audits", "conversations", "projects"):
                await db[name].delete_many({"project_api_id": project_id})
    out.append(f"RESULT: {'PASS' if ok else 'FAIL'}")
    print("\n".join(out))
    return ok


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claude-code", action="store_true", help="use Claude through the Claude Code login")
    args = parser.parse_args()
    from app import services

    model = None
    if args.claude_code:
        from app.agent import models as agent_models
        from claude_code_model import ClaudeCodeChatModel

        model = ClaudeCodeChatModel()

        async def claude_models(project):
            return [model]

        agent_models.build_chat_models = claude_models
    await services.start_execution_services()
    try:
        results = await asyncio.gather(run_scenario("single agent", []), run_scenario("supervisor", AGENTS))
    finally:
        await services.stop_execution_services()
    if model:
        print(f"\nreal model calls: {len(model.calls)}")
        for call in model.calls:
            print(f"  {call}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
