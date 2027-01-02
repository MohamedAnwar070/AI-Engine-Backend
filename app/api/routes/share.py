"""Share links and documents (admin), and the public chat API (visitors)."""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, Header, Request

from app.auth import Principal, require_permission, write_governance_audit
from app.core.errors import AppError, BadRequestError
from app.core.locks import shared_lock
from app.documents import service as documents
from app.integrations import openapi_import
from app.schemas import MessageResponse, NodeCreate
from app.share import links, public
from app.share.schemas import (
    LinkResponse,
    LinkSecretResponse,
    LinkWrite,
    OpenApiImportRequest,
    OpenApiSource,
    PublicChatState,
    PublicLinkInfo,
    PublicMessageRequest,
    PublicSession,
    SessionRequest,
    TestUser,
    ToolImportResult,
)
from app.share.visitors import (
    PublicError,
    authenticate,
    count_upload,
    open_link,
    start_session,
)

router = APIRouter()

_MAX_FILE_BYTES = 10 * 1024 * 1024
_MAX_SPEC_BYTES = 5 * 1024 * 1024


# --- Links -------------------------------------------------------------------


@router.get("/api/projects/{project_api_id}/links", response_model=List[LinkResponse], tags=["links"])
async def list_links_route(
    project_api_id: str, _: Principal = Depends(require_permission("links:read"))
) -> List[LinkResponse]:
    return await links.list_links(project_api_id)


@router.post("/api/projects/{project_api_id}/links", response_model=LinkSecretResponse, tags=["links"])
async def create_link_route(
    project_api_id: str,
    payload: LinkWrite,
    principal: Principal = Depends(require_permission("links:manage")),
) -> LinkSecretResponse:
    created = await links.create_link(project_api_id, payload)
    await write_governance_audit(
        "share_link_created", "chat_link", created.link.link_id, principal,
        {"project_api_id": project_api_id, "access": payload.access},
    )
    return created


@router.put("/api/links/{link_id}", response_model=LinkResponse, tags=["links"])
async def update_link_route(
    link_id: str,
    payload: LinkWrite,
    principal: Principal = Depends(require_permission("links:manage")),
) -> LinkResponse:
    updated = await links.update_link(link_id, payload)
    await write_governance_audit(
        "share_link_updated", "chat_link", link_id, principal,
        {"enabled": payload.enabled, "access": payload.access},
    )
    return updated


@router.delete("/api/links/{link_id}", response_model=MessageResponse, tags=["links"])
async def delete_link_route(
    link_id: str, principal: Principal = Depends(require_permission("links:manage"))
) -> MessageResponse:
    await links.delete_link(link_id)
    await write_governance_audit("share_link_deleted", "chat_link", link_id, principal)
    return MessageResponse(message="Link deleted")


@router.post("/api/links/{link_id}/secret", response_model=LinkSecretResponse, tags=["links"])
async def rotate_link_secret_route(
    link_id: str, principal: Principal = Depends(require_permission("links:manage"))
) -> LinkSecretResponse:
    rotated = await links.rotate_secret(link_id)
    await write_governance_audit("share_link_secret_replaced", "chat_link", link_id, principal)
    return rotated


@router.post("/api/links/{link_id}/test-user", tags=["links"])
async def link_test_user_route(
    link_id: str, user: TestUser, _: Principal = Depends(require_permission("links:manage"))
) -> Dict[str, str]:
    return {"user_token": await links.create_test_user_token(link_id, user)}


# --- Documents ---------------------------------------------------------------


async def _read_upload(request: Request) -> tuple[str, bytes]:
    """Read one uploaded file, refusing oversized requests before storing them."""
    too_large = AppError("The file is larger than 10 MB", code="file_too_large", status_code=413)
    declared = request.headers.get("content-length", "")
    if not declared.isdigit():
        raise AppError("The upload has no size", code="length_required", status_code=411)
    if int(declared) > _MAX_FILE_BYTES + 100_000:
        raise too_large
    async with request.form(max_files=1, max_fields=1) as form:
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            raise BadRequestError("Choose a file to upload", code="file_missing")
        data = await upload.read(_MAX_FILE_BYTES + 1)
        name = upload.filename or "file"
    if len(data) > _MAX_FILE_BYTES:
        raise too_large
    return name, data


def _document(doc: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "document_id", "filename", "size", "status", "error", "page_count",
        "chunk_count", "embedding_model", "created_at",
    )
    return {
        **{key: doc.get(key) for key in keys},
        "created_at": links.as_utc(doc.get("created_at")),
        "uploaded_by_visitor": bool(doc.get("owner_id")),
    }


@router.get("/api/projects/{project_api_id}/documents", tags=["documents"])
async def list_documents_route(
    project_api_id: str, _: Principal = Depends(require_permission("documents:read"))
) -> List[Dict[str, Any]]:
    return [_document(doc) for doc in await documents.list_all_documents(project_api_id)]


@router.post("/api/projects/{project_api_id}/documents", tags=["documents"])
async def upload_document_route(
    project_api_id: str,
    request: Request,
    background: BackgroundTasks,
    _: Principal = Depends(require_permission("documents:manage")),
) -> Dict[str, Any]:
    from app.services import get_project_document

    await get_project_document(project_api_id)
    name, data = await _read_upload(request)
    doc = await documents.create_document(project_api_id, name, data)
    background.add_task(documents.process_document, doc["document_id"], data)
    return _document(doc)


@router.delete(
    "/api/projects/{project_api_id}/documents/{document_id}",
    response_model=MessageResponse,
    tags=["documents"],
)
async def delete_document_route(
    project_api_id: str,
    document_id: str,
    _: Principal = Depends(require_permission("documents:manage")),
) -> MessageResponse:
    await documents.delete_any_document(project_api_id, document_id)
    return MessageResponse(message="Document deleted")


# --- OpenAPI import ----------------------------------------------------------


async def _load_spec(source: OpenApiSource) -> Dict[str, Any]:
    if bool(source.text) == bool(source.url):
        raise BadRequestError("Give either a file or an address", code="openapi_source")
    text = source.text
    if source.url:
        if not source.url.lower().startswith(("http://", "https://")):
            raise BadRequestError("The address must start with http or https", code="openapi_source")
        try:
            async with httpx.AsyncClient(timeout=15, follow_redirects=True, max_redirects=3) as client:
                async with client.stream("GET", source.url) as response:
                    response.raise_for_status()
                    body = b""
                    async for part in response.aiter_bytes():
                        body += part
                        if len(body) > _MAX_SPEC_BYTES:
                            raise BadRequestError("The file is larger than 5 MB", code="openapi_too_large")
        except httpx.HTTPError as exc:
            raise BadRequestError(
                "The file could not be loaded from that address", code="openapi_unreachable"
            ) from exc
        text = body.decode("utf-8", errors="replace")
    # Parsing a large YAML file takes seconds; keep the server responsive.
    return await asyncio.to_thread(openapi_import.parse_spec, text or "")


@router.post("/api/projects/{project_api_id}/openapi/preview", tags=["tools"])
async def preview_openapi_route(
    project_api_id: str,
    source: OpenApiSource,
    _: Principal = Depends(require_permission("nodes:write")),
) -> Dict[str, Any]:
    from app.services import get_project_document

    await get_project_document(project_api_id)
    return await asyncio.to_thread(openapi_import.preview, await _load_spec(source))


@router.post(
    "/api/projects/{project_api_id}/openapi/import",
    response_model=ToolImportResult,
    tags=["tools"],
)
async def import_openapi_route(
    project_api_id: str,
    payload: OpenApiImportRequest,
    principal: Principal = Depends(require_permission("nodes:write")),
) -> ToolImportResult:
    from app.services import create_node, get_nodes_by_project_document

    spec = await _load_spec(OpenApiSource(text=payload.text, url=payload.url))
    tools = await asyncio.to_thread(
        openapi_import.build_tools,
        spec,
        selected=payload.selected,
        base_url=payload.base_url,
        auth_header=payload.auth_header,
        auth_value=payload.auth_value,
        user_bindings=payload.user_bindings,
        approve_changes=payload.approve_changes,
    )
    taken = {node["name"] for node in await get_nodes_by_project_document(project_api_id)}
    created: List[str] = []
    skipped: List[Dict[str, Any]] = []
    for tool in tools:
        if tool["name"] in taken:
            skipped.append({"name": tool["name"], "reason": "A tool with this name already exists"})
            continue
        await create_node(NodeCreate(project_api_id=project_api_id, **tool))
        taken.add(tool["name"])
        created.append(tool["name"])
    await write_governance_audit(
        "tools_imported_from_openapi", "project", project_api_id, principal,
        {"created": created, "skipped": len(skipped)},
    )
    return ToolImportResult(created=created, skipped=skipped)


# --- Public chat -------------------------------------------------------------


async def visitor_session(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    return await authenticate(authorization)


@router.get("/api/public/links/{slug}", response_model=PublicLinkInfo, tags=["public chat"])
async def public_link_route(slug: str) -> PublicLinkInfo:
    link = await open_link(slug)
    return PublicLinkInfo(**{key: link[key] for key in PublicLinkInfo.model_fields})


@router.post("/api/public/links/{slug}/session", response_model=PublicSession, tags=["public chat"])
async def public_session_route(slug: str, payload: SessionRequest, request: Request) -> PublicSession:
    address = request.client.host if request.client else "unknown"
    return await start_session(slug, payload.user_token, address)


@router.get("/api/public/chat", response_model=PublicChatState, tags=["public chat"])
async def public_chat_state_route(
    session: Dict[str, Any] = Depends(visitor_session),
) -> PublicChatState:
    return await public.get_state(session)


@router.post("/api/public/chat", response_model=PublicChatState, tags=["public chat"])
async def public_chat_route(
    payload: PublicMessageRequest, session: Dict[str, Any] = Depends(visitor_session)
) -> PublicChatState:
    return await public.send_message(
        session, payload.message, new_conversation=payload.new_conversation
    )


@router.post("/api/public/chat/retry", response_model=PublicChatState, tags=["public chat"])
async def public_retry_route(session: Dict[str, Any] = Depends(visitor_session)) -> PublicChatState:
    return await public.retry_message(session)


def _uploads_allowed(session: Dict[str, Any]) -> tuple[str, str]:
    if not session["link"]["allow_uploads"]:
        raise PublicError("This chat does not accept files", code="uploads_off", status_code=403)
    return session["link"]["project_api_id"], session["visitor"]["visitor_id"]


def _visitor_document(doc: Dict[str, Any]) -> Dict[str, Any]:
    return {key: doc.get(key) for key in ("document_id", "filename", "status", "error")}


@router.get("/api/public/documents", tags=["public chat"])
async def public_documents_route(
    session: Dict[str, Any] = Depends(visitor_session),
) -> List[Dict[str, Any]]:
    project, visitor_id = _uploads_allowed(session)
    own = await documents.list_documents(project, owner_id=visitor_id, include_shared=False)
    return [_visitor_document(doc) for doc in own]


@router.post("/api/public/documents", tags=["public chat"])
async def public_upload_route(
    request: Request,
    background: BackgroundTasks,
    session: Dict[str, Any] = Depends(visitor_session),
) -> Dict[str, Any]:
    project, visitor_id = _uploads_allowed(session)
    limit = session["link"]["limits"]["files_per_visitor"]
    name, data = await _read_upload(request)
    async with shared_lock(
        f"upload:{visitor_id}",
        message="Another file is still being added. Try again in a moment.",
        code="still_uploading",
        wait_seconds=10,
    ):
        own = await documents.list_documents(project, owner_id=visitor_id, include_shared=False)
        if len(own) >= limit:
            raise PublicError(
                f"You can keep up to {limit} files. Remove one first.",
                code="limit_reached",
                status_code=429,
            )
        await count_upload(session["link"], session["visitor"])
        doc = await documents.create_document(project, name, data, owner_id=visitor_id)
    background.add_task(documents.process_document, doc["document_id"], data)
    return _visitor_document(doc)


@router.delete("/api/public/documents/{document_id}", response_model=MessageResponse, tags=["public chat"])
async def public_delete_document_route(
    document_id: str, session: Dict[str, Any] = Depends(visitor_session)
) -> MessageResponse:
    project, visitor_id = _uploads_allowed(session)
    await documents.delete_document(project, document_id, owner_id=visitor_id)
    return MessageResponse(message="File removed")
