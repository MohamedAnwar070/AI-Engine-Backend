"""Admin side of share links."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId
from jose import jwt

from app.core.errors import BadRequestError, NotFoundError
from app.core.secrets import decrypt_secret, encrypt_secret
from app.database import db
from app.share.schemas import LinkResponse, LinkSecretResponse, LinkWrite, TestUser

links = db["chat_links"]
usage = db["chat_usage"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: Optional[datetime]) -> Optional[datetime]:
    """MongoDB returns UTC times without a zone."""
    return value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else value


async def ensure_share_indexes() -> None:
    await links.create_index("slug", unique=True)
    await links.create_index("project_api_id")
    await db["visitors"].create_index("visitor_id", unique=True)
    await db["visitors"].create_index("project_api_id")
    await usage.create_index("expires_at", expireAfterSeconds=0)
    await db["conversations"].create_index("conversation_id")
    await db["conversations"].create_index([("project_api_id", 1), ("session_id", 1)])
    await db["conversations"].create_index("pending_approval.requested_at", sparse=True)


async def _public(doc: Dict[str, Any]) -> LinkResponse:
    counter = await usage.find_one({"_id": f"{doc['link_id']}:day:{utc_now():%Y%m%d}"})
    return LinkResponse(
        **{key: doc[key] for key in LinkWrite.model_fields if key not in {"limits", "expires_at"}},
        limits=doc["limits"],
        expires_at=as_utc(doc.get("expires_at")),
        link_id=doc["link_id"],
        slug=doc["slug"],
        project_api_id=doc["project_api_id"],
        messages_today=int((counter or {}).get("count", 0)),
        created_at=as_utc(doc["created_at"]),
        updated_at=as_utc(doc["updated_at"]),
    )


async def _require_graph_project(project_api_id: str) -> None:
    from app.services import get_project_document

    project = await get_project_document(project_api_id)
    if project.get("engine_mode") != "graph":
        raise BadRequestError(
            "Share links need Graph mode, because only Graph mode asks for approval "
            "and knows who the visitor is. Change the project's mode first.",
            code="graph_mode_required",
        )


async def get_link(link_id: str) -> Dict[str, Any]:
    doc = await links.find_one({"link_id": link_id})
    if not doc:
        raise NotFoundError("This link does not exist", code="link_not_found")
    return doc


async def list_links(project_api_id: str) -> List[LinkResponse]:
    docs = await links.find({"project_api_id": project_api_id}).sort("created_at", -1).to_list(100)
    return [await _public(doc) for doc in docs]


async def create_link(project_api_id: str, payload: LinkWrite) -> LinkSecretResponse:
    await _require_graph_project(project_api_id)
    secret = secrets.token_urlsafe(32)
    now = utc_now()
    doc = {
        **payload.model_dump(),
        "link_id": f"link_{ObjectId()}",
        "slug": secrets.token_urlsafe(16),
        "project_api_id": project_api_id,
        "signing_secret_encrypted": encrypt_secret(secret),
        # Part of every visitor session, so replacing the secret ends them all.
        "secret_version": 1,
        "created_at": now,
        "updated_at": now,
    }
    await links.insert_one(doc)
    return LinkSecretResponse(link=await _public(doc), signing_secret=secret)


async def update_link(link_id: str, payload: LinkWrite) -> LinkResponse:
    current = await get_link(link_id)
    if payload.enabled:
        await _require_graph_project(current["project_api_id"])
    change: Dict[str, Any] = {"$set": {**payload.model_dump(), "updated_at": utc_now()}}
    if payload.access != current["access"]:
        # Sessions opened under the old rule must not outlive it.
        change["$inc"] = {"secret_version": 1}
    await links.update_one({"link_id": link_id}, change)
    return await _public(await get_link(link_id))


async def delete_link(link_id: str) -> None:
    """Remove the link, its visitors' files and their stored identity.

    Their conversations stay, as the project's record of what was done.
    """
    from app.documents.service import delete_owner_documents

    link = await get_link(link_id)
    # Off first, so nobody can add anything while the rest is removed.
    await links.update_one({"link_id": link_id}, {"$set": {"enabled": False}})
    visitor_ids = await db["visitors"].distinct("visitor_id", {"link_id": link_id})
    await delete_owner_documents(link["project_api_id"], visitor_ids)
    await db["conversations"].update_many(
        {"link_id": link_id}, {"$unset": {"pending_approval": ""}}
    )
    await db["visitors"].delete_many({"link_id": link_id})
    await links.delete_one({"link_id": link_id})


async def rotate_secret(link_id: str) -> LinkSecretResponse:
    await get_link(link_id)
    secret = secrets.token_urlsafe(32)
    await links.update_one(
        {"link_id": link_id},
        {
            "$set": {"signing_secret_encrypted": encrypt_secret(secret), "updated_at": utc_now()},
            "$inc": {"secret_version": 1},
        },
    )
    return LinkSecretResponse(link=await _public(await get_link(link_id)), signing_secret=secret)


async def create_test_user_token(link_id: str, user: TestUser) -> str:
    """What the customer's own backend would sign, so an admin can try the link as a user."""
    link = await get_link(link_id)
    claims = {
        "sub": user.id,
        "name": user.name,
        "email": user.email,
        "api_token": user.token,
        "exp": utc_now() + timedelta(minutes=30),
    }
    return jwt.encode(
        claims, decrypt_secret(link["signing_secret_encrypted"]), algorithm="HS256"
    )
