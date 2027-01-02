"""A lock shared by all engine processes, kept in MongoDB.

The holder renews it while it works. If the process dies, the lock ends by
itself after ``_LEASE_SECONDS``.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator

from pymongo.errors import DuplicateKeyError, PyMongoError

from app.core.errors import AppError
from app.database import db

logger = logging.getLogger(__name__)

_locks = db["engine_locks"]
_LEASE_SECONDS = 90
_RENEW_SECONDS = 25


def _until() -> datetime:
    return datetime.now(timezone.utc) + timedelta(seconds=_LEASE_SECONDS)


async def _try_lock(key: str, holder: str) -> bool:
    try:
        await _locks.update_one(
            {"_id": key, "until": {"$lte": datetime.now(timezone.utc)}},
            {"$set": {"holder": holder, "until": _until()}},
            upsert=True,
        )
        return True
    except DuplicateKeyError:  # exists and has not ended
        return False


async def _keep(key: str, holder: str) -> None:
    while True:
        await asyncio.sleep(_RENEW_SECONDS)
        try:
            await _locks.update_one({"_id": key, "holder": holder}, {"$set": {"until": _until()}})
        except PyMongoError:
            logger.warning("Could not renew lock %s", key)


@asynccontextmanager
async def shared_lock(
    key: str, *, message: str, code: str, wait_seconds: float = 0
) -> AsyncIterator[None]:
    """Hold ``key``, or refuse with 409 when someone else keeps it."""
    holder = secrets.token_hex(8)
    deadline = asyncio.get_running_loop().time() + wait_seconds
    while not await _try_lock(key, holder):
        if asyncio.get_running_loop().time() >= deadline:
            raise AppError(message, code=code, status_code=409)
        await asyncio.sleep(0.05)
    renewal = asyncio.create_task(_keep(key, holder))
    try:
        yield
    finally:
        renewal.cancel()
        await _locks.delete_one({"_id": key, "holder": holder})
