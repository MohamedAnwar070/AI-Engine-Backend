from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Query

from app.agent.service import (
    describe_project_graph,
    get_run_history,
    get_run_state,
    list_pending_approvals,
    list_project_mcp_tools,
    recover_graph_run,
    resume_graph_run,
)
from app.auth import Principal, require_permission
from app.schemas import (
    AgentCheckpointSummary,
    AgentResumeRequest,
    AgentRunStateResponse,
    ChatResponse,
    McpToolInfo,
)

router = APIRouter(tags=["agent"])


@router.post("/api/agent/runs/{conversation_id}/resume", response_model=ChatResponse)
async def resume_agent_run_route(
    conversation_id: str,
    request: AgentResumeRequest,
    principal: Principal = Depends(require_permission("agent:approve")),
) -> ChatResponse:
    return await resume_graph_run(
        conversation_id,
        approved=request.approved,
        approval_id=request.approval_id,
        reason=request.reason,
        actor=principal,
    )


@router.post("/api/agent/runs/{conversation_id}/recover", response_model=ChatResponse)
async def recover_agent_run_route(
    conversation_id: str,
    _: Principal = Depends(require_permission("agent:approve")),
) -> ChatResponse:
    return await recover_graph_run(conversation_id)


@router.get("/api/agent/runs/{conversation_id}/state", response_model=AgentRunStateResponse)
async def agent_run_state_route(
    conversation_id: str,
    _: Principal = Depends(require_permission("agent:read")),
) -> AgentRunStateResponse:
    return await get_run_state(conversation_id)


@router.get(
    "/api/agent/runs/{conversation_id}/history",
    response_model=List[AgentCheckpointSummary],
)
async def agent_run_history_route(
    conversation_id: str,
    limit: int = Query(default=20, ge=1, le=100),
    _: Principal = Depends(require_permission("agent:read")),
) -> List[AgentCheckpointSummary]:
    return await get_run_history(conversation_id, limit=limit)


@router.get("/api/projects/{project_api_id}/agent/graph")
async def project_agent_graph_route(
    project_api_id: str,
    _: Principal = Depends(require_permission("agent:read")),
) -> Dict[str, Any]:
    return await describe_project_graph(project_api_id)


@router.get("/api/projects/{project_api_id}/mcp/tools", response_model=List[McpToolInfo])
async def project_mcp_tools_route(
    project_api_id: str,
    _: Principal = Depends(require_permission("mcp:use")),
) -> List[McpToolInfo]:
    return await list_project_mcp_tools(project_api_id)


@router.get("/api/approvals")
async def pending_approvals_route(
    _: Principal = Depends(require_permission("agent:approve")),
) -> List[Dict[str, Any]]:
    return await list_pending_approvals()
