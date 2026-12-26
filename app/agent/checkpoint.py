"""Checkpointer for graph mode.

A checkpointer saves the graph state after every step, keyed by
``thread_id`` (the engine uses the conversation id). That is what makes
pause-for-approval, resume, and recovery after a restart possible.
"""

from __future__ import annotations

from typing import Optional

from langgraph.checkpoint.base import BaseCheckpointSaver

from app.config import Config

_checkpointer: Optional[BaseCheckpointSaver] = None


def get_checkpointer() -> BaseCheckpointSaver:
    """Process-wide MongoDB checkpointer on the engine's own database."""
    global _checkpointer
    if _checkpointer is None:
        from langgraph.checkpoint.mongodb import MongoDBSaver
        from pymongo import MongoClient

        _checkpointer = MongoDBSaver(
            MongoClient(Config.MONGODB_URL),
            db_name=Config.DATABASE_NAME,
            checkpoint_collection_name=Config.AGENT_CHECKPOINT_COLLECTION,
            writes_collection_name=Config.AGENT_CHECKPOINT_WRITES_COLLECTION,
        )
    return _checkpointer


def set_checkpointer(checkpointer: Optional[BaseCheckpointSaver]) -> None:
    """Replace the checkpointer (tests) or reset it with ``None``."""
    global _checkpointer
    _checkpointer = checkpointer
