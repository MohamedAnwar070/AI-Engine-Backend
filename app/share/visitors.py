"""Who is on the other side of a share link, and how much they may use it."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from jose import JWTError, jwt

from app.config import Config
from app.core.errors import AppError, AuthenticationError, NotFoundError
from app.core.secrets import decrypt_secret, encrypt_secret
from app.core.security import TOKEN_ISSUER
from app.database import db
from app.share.links import as_utc, links, usage, utc_now
from app.share.schemas import PublicSession

visitors = db["visitors"]

_VISITOR_TOKEN = "visitor"
_SESSION_SECONDS = 12 * 3600
_MAX_USER_TOKEN_SECONDS = 24 * 3600
_SESSIONS_PER_ADDRESS_PER_HOUR = 60
_TURN_LOCK_SECONDS = 240


class PublicError(AppError):
    """An error whose message is written for visitors."""

    def __init__(self, message: str, *, code: str, status_code: int) -> None:
        super().__init__(message, code=code, status_code=status_code)


def _signing_key() -> str:
    if not Config.JWT_SECRET_KEY:
        raise PublicError("The chat is not set up yet", code="link_unavailable", status_code=503)
    return Config.JWT_SECRET_KEY


async def open_link(slug: str) -> Dict[str, Any]:
    link = await links.find_one({"slug": slug})
    # One answer for unknown, switched off and expired: nothing to learn by guessing.
    expires_at = as_utc((link or {}).get("expires_at"))
    if not link or not link["enabled"] or (expires_at and expires_at <= utc_now()):
        raise NotFoundError("This chat is not available", code="link_unavailable")
    return link


def _read_user_token(link: Dict[str, Any], user_token: str) -> Dict[str, Any]:
    """Check the token signed by the customer's own backend."""
    refused = AuthenticationError("Please sign in again", code="user_token_invalid")
    try:
        claims = jwt.decode(
            user_token,
            decrypt_secret(link["signing_secret_encrypted"]),
            algorithms=["HS256"],
            options={"verify_aud": False, "require_exp": True, "require_sub": True},
        )
    except (JWTError, ValueError) as exc:
        raise refused from exc
    subject = str(claims.get("sub") or "").strip()
    if not subject or len(subject) > 200:
        raise refused
    if int(claims["exp"]) > utc_now().timestamp() + _MAX_USER_TOKEN_SECONDS:
        raise AuthenticationError(
            "The sign-in token must expire within 24 hours", code="user_token_too_long"
        )
    return claims


async def start_session(slug: str, user_token: Optional[str], address: str) -> PublicSession:
    link = await open_link(slug)
    address_hash = hmac.new(_signing_key().encode(), address.encode(), hashlib.sha256).hexdigest()[:24]
    await _count(
        f"{link['link_id']}:open:{address_hash}:{utc_now():%Y%m%d%H}",
        _SESSIONS_PER_ADDRESS_PER_HOUR,
        "Too many new chats from this network. Try again later.",
        3600,
    )
    now = utc_now()
    expires_at = now + timedelta(seconds=_SESSION_SECONDS)
    profile: Dict[str, Any] = {"subject": None, "name": "", "email": "", "api_token_encrypted": ""}
    if link["access"] == "signed":
        if not user_token:
            raise AuthenticationError("Please sign in first", code="user_token_required")
        claims = _read_user_token(link, user_token)
        # The same person gets the same id, so their conversation continues.
        visitor_id = "vis_" + hashlib.sha256(
            f"{link['link_id']}\0{str(claims['sub']).strip()}".encode()
        ).hexdigest()[:40]
        expires_at = min(expires_at, datetime.fromtimestamp(int(claims["exp"]), timezone.utc))
        profile = {
            "subject": str(claims["sub"]).strip(),
            "name": str(claims.get("name") or "")[:200],
            "email": str(claims.get("email") or "")[:320],
            "api_token_encrypted": encrypt_secret(str(claims.get("api_token") or "")),
        }
    else:
        visitor_id = "vis_" + secrets.token_urlsafe(24)
    await visitors.update_one(
        {"visitor_id": visitor_id},
        {
            "$set": {
                **profile,
                "link_id": link["link_id"],
                "project_api_id": link["project_api_id"],
                "last_seen_at": now,
            },
            "$setOnInsert": {"created_at": now},
        },
        upsert=True,
    )
    token = jwt.encode(
        {
            "sub": visitor_id,
            "link": link["link_id"],
            "ver": link["secret_version"],
            "typ": _VISITOR_TOKEN,
            "iss": TOKEN_ISSUER,
            "exp": expires_at,
        },
        _signing_key(),
        algorithm=Config.JWT_ALGORITHM,
    )
    return PublicSession(
        token=token,
        expires_in=max(1, int((expires_at - now).total_seconds())),
        user_name=profile["name"],
    )


async def authenticate(authorization: Optional[str]) -> Dict[str, Any]:
    """Resolve a visitor token to ``{visitor, link}``, or refuse."""
    ended = AuthenticationError("This chat session has ended", code="session_ended")
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise ended
    try:
        claims = jwt.decode(
            token, _signing_key(), algorithms=[Config.JWT_ALGORITHM], issuer=TOKEN_ISSUER
        )
    except JWTError as exc:
        raise ended from exc
    if claims.get("typ") != _VISITOR_TOKEN:
        raise ended
    link = await links.find_one({"link_id": claims.get("link")})
    visitor = await visitors.find_one(
        {"visitor_id": claims.get("sub"), "link_id": claims.get("link")}
    )
    if not link or not visitor or claims.get("ver") != link["secret_version"]:
        raise ended
    await open_link(link["slug"])  # switched off or expired since the session began
    return {"visitor": visitor, "link": link}


def _as_user(visitor: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not visitor.get("subject"):
        return None
    return {
        "id": visitor["subject"],
        "email": visitor.get("email") or "",
        "name": visitor.get("name") or "",
        "token": decrypt_secret(visitor.get("api_token_encrypted") or ""),
    }


async def load_user(visitor_id: str) -> Optional[Dict[str, Any]]:
    visitor = await visitors.find_one({"visitor_id": visitor_id})
    return _as_user(visitor) if visitor else None


async def describe_visitors(visitor_ids: List[str]) -> Dict[str, str]:
    """A short label for approvers: name or email, and the id used by the API."""
    labels = {}
    async for visitor in visitors.find({"visitor_id": {"$in": visitor_ids}}):
        subject = visitor.get("subject")
        who = visitor.get("name") or visitor.get("email")
        if subject:
            labels[visitor["visitor_id"]] = f"{who} (user {subject})" if who else f"User {subject}"
        else:
            labels[visitor["visitor_id"]] = "Visitor who is not signed in"
    return labels


async def _count(key: str, limit: int, message: str, ttl_seconds: int) -> None:
    """Add one to a shared counter and refuse when it passes the limit."""
    doc = await usage.find_one_and_update(
        {"_id": key},
        {
            "$inc": {"count": 1},
            "$setOnInsert": {"expires_at": utc_now() + timedelta(seconds=ttl_seconds * 2)},
        },
        upsert=True,
        return_document=True,
    )
    if doc["count"] > limit:
        raise PublicError(message, code="limit_reached", status_code=429)


async def count_message(link: Dict[str, Any], visitor: Dict[str, Any]) -> None:
    """Counted before the model is called, so refused messages cost nothing."""
    limits, now = link["limits"], utc_now()
    person = f"{link['link_id']}:{visitor['visitor_id']}"
    await _count(
        f"{person}:{now:%Y%m%d%H%M}",
        limits["messages_per_minute"],
        "You are sending messages very quickly. Wait a minute and try again.",
        60,
    )
    await _count(
        f"{person}:{now:%Y%m%d}",
        limits["messages_per_visitor_per_day"],
        "You have reached today's message limit. Please come back tomorrow.",
        86400,
    )
    await _count(
        f"{link['link_id']}:day:{now:%Y%m%d}",
        limits["messages_per_day"],
        "This chat has reached its limit for today. Please come back tomorrow.",
        86400,
    )


async def count_upload(link: Dict[str, Any], visitor: Dict[str, Any]) -> None:
    """Reading a file costs money too, even when it is removed again."""
    limits, today = link["limits"], f"{utc_now():%Y%m%d}"
    await _count(
        f"{link['link_id']}:{visitor['visitor_id']}:files:{today}",
        limits["files_per_visitor"] * 3,
        "You have added many files today. Please come back tomorrow.",
        86400,
    )
    await _count(
        f"{link['link_id']}:files:{today}",
        limits["messages_per_day"],
        "This chat cannot take more files today. Please come back tomorrow.",
        86400,
    )


async def begin_turn(visitor_id: str) -> str:
    """One answer at a time per visitor; two at once would mix up the saved run."""
    now, turn = utc_now(), secrets.token_hex(8)
    locked = await visitors.find_one_and_update(
        {
            "visitor_id": visitor_id,
            "$or": [{"busy_until": None}, {"busy_until": {"$lte": now}}],
        },
        {"$set": {"busy_until": now + timedelta(seconds=_TURN_LOCK_SECONDS), "turn": turn}},
    )
    if not locked:
        raise PublicError(
            "Still working on your last message", code="still_answering", status_code=409
        )
    return turn


async def end_turn(visitor_id: str, turn: str) -> None:
    await visitors.update_one(
        {"visitor_id": visitor_id, "turn": turn}, {"$set": {"busy_until": None}}
    )


def visitor_context(session: Dict[str, Any]) -> Dict[str, Any]:
    visitor = session["visitor"]
    return {
        "visitor_id": visitor["visitor_id"],
        "link_id": session["link"]["link_id"],
        "user": _as_user(visitor),
    }
