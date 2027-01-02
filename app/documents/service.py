"""Store, process, list and delete uploaded documents."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from bson import ObjectId
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError

from app.core.errors import NotFoundError
from app.database import db
from app.documents import embeddings
from app.documents.chunking import Chunk, chunk_blocks, contextual_text
from app.documents.extract import (
    MAX_CHUNKS,
    TOO_LONG_MESSAGE,
    DocumentError,
    check_file,
    extract_document,
)

logger = logging.getLogger(__name__)

documents_collection = db["documents"]
chunks_collection = db["document_chunks"]

MAX_FILENAME_CHARS = 200


async def ensure_document_indexes() -> None:
    await documents_collection.create_index(
        [("document_id", ASCENDING)], unique=True, name="documents_document_id_idx"
    )
    # Also stops two simultaneous uploads of the same file.
    await documents_collection.create_index(
        [("project_api_id", ASCENDING), ("owner_id", ASCENDING), ("sha256", ASCENDING)],
        unique=True,
        name="documents_project_owner_sha256_idx",
    )
    await chunks_collection.create_index(
        [("chunk_id", ASCENDING)], unique=True, name="document_chunks_chunk_id_idx"
    )
    await chunks_collection.create_index(
        [("project_api_id", ASCENDING), ("owner_id", ASCENDING), ("document_id", ASCENDING)],
        name="document_chunks_project_owner_idx",
    )
    await chunks_collection.create_index(
        [("document_id", ASCENDING)], name="document_chunks_document_id_idx"
    )


def visible_to(project_api_id: str, owner_id: Optional[str]) -> Dict[str, Any]:
    """Database filter for what one person may see: shared items and their own."""
    owners = [None] if owner_id is None else [None, owner_id]
    return {"project_api_id": project_api_id, "owner_id": {"$in": owners}}


async def create_document(
    project_api_id: str, filename: str, data: bytes, owner_id: Optional[str] = None
) -> Dict[str, Any]:
    """Validate and record an upload. Call process_document afterwards."""
    if owner_id is not None and not owner_id.strip():
        # Every visitor with a blank id would share these documents.
        raise ValueError("owner_id must be None or a non-empty string")
    filename = _clean_filename(filename)
    await asyncio.to_thread(check_file, filename, data)
    sha256 = hashlib.sha256(data).hexdigest()

    same_file = {"project_api_id": project_api_id, "owner_id": owner_id, "sha256": sha256}
    existing = await documents_collection.find_one(same_file)
    if existing and existing["status"] != "failed":
        raise _duplicate(existing["filename"])
    if existing:
        await _remove({"document_id": existing["document_id"], "status": "failed"})

    document = {
        "document_id": f"doc_{ObjectId()}",
        **same_file,
        "filename": filename,
        "size": len(data),
        "status": "processing",
        "error": None,
        "page_count": None,
        "chunk_count": 0,
        "embedding_model": None,
        "created_at": datetime.now(timezone.utc),
    }
    try:
        # insert_one adds an _id to the dict it is given.
        await documents_collection.insert_one(dict(document))
    except DuplicateKeyError:
        raise _duplicate(filename) from None
    return document


async def process_document(document_id: str, data: bytes) -> None:
    """Extract, chunk, embed and store. Records failures instead of raising."""
    document = await documents_collection.find_one(
        {"document_id": document_id, "status": "processing"}
    )
    if document is None:
        return
    try:
        extracted = await extract_document(document["filename"], data)
        chunks = await asyncio.to_thread(chunk_blocks, extracted.blocks)
        if len(chunks) > MAX_CHUNKS:
            raise DocumentError(TOO_LONG_MESSAGE, code="document_too_long")
        model, vectors = await _embed_chunks(document, chunks)
        await _store_chunks(document, chunks, vectors)
        finished = await documents_collection.update_one(
            {"document_id": document_id, "status": "processing"},
            {
                "$set": {
                    "status": "ready",
                    "page_count": extracted.page_count,
                    "chunk_count": len(chunks),
                    "embedding_model": model,
                }
            },
        )
        if not finished.matched_count:
            # Deleted while it was being processed.
            await chunks_collection.delete_many({"document_id": document_id})
    except DocumentError as exc:
        await _fail(document_id, exc.message)
    except Exception:
        logger.exception("Processing document %s failed", document_id)
        await _fail(document_id, "This document could not be processed. Try uploading it again.")


async def list_documents(
    project_api_id: str, owner_id: Optional[str] = None, include_shared: bool = True
) -> List[Dict[str, Any]]:
    """Newest first. Without an owner_id, only shared documents are listed."""
    query = visible_to(project_api_id, owner_id)
    if owner_id is not None and not include_shared:
        query["owner_id"] = owner_id
    cursor = documents_collection.find(query, {"_id": 0})
    return await cursor.sort([("created_at", DESCENDING), ("_id", DESCENDING)]).to_list(None)


async def delete_document(
    project_api_id: str, document_id: str, *, owner_id: Optional[str]
) -> None:
    """Delete one document. owner_id must match exactly; None means shared."""
    removed = await _remove(
        {"project_api_id": project_api_id, "document_id": document_id, "owner_id": owner_id}
    )
    if not removed:
        raise NotFoundError("Document not found", code="document_not_found")


async def list_all_documents(project_api_id: str) -> List[Dict[str, Any]]:
    """For the project's admin: shared files and those visitors added."""
    cursor = documents_collection.find({"project_api_id": project_api_id}, {"_id": 0})
    return await cursor.sort([("created_at", DESCENDING), ("_id", DESCENDING)]).to_list(None)


async def delete_any_document(project_api_id: str, document_id: str) -> None:
    if not await _remove({"project_api_id": project_api_id, "document_id": document_id}):
        raise NotFoundError("Document not found", code="document_not_found")


async def delete_owner_documents(project_api_id: str, owner_ids: List[str]) -> None:
    query = {"project_api_id": project_api_id, "owner_id": {"$in": owner_ids}}
    await documents_collection.delete_many(query)
    await chunks_collection.delete_many(query)


async def delete_project_documents(project_api_id: str) -> int:
    result = await documents_collection.delete_many({"project_api_id": project_api_id})
    await chunks_collection.delete_many({"project_api_id": project_api_id})
    return result.deleted_count


async def fail_stuck_documents() -> int:
    """At start-up, close uploads that a restart interrupted."""
    stuck = await documents_collection.distinct("document_id", {"status": "processing"})
    for document_id in stuck:
        await _fail(document_id, "Processing was interrupted. Upload this document again.")
    return len(stuck)


async def has_searchable_documents(project_api_id: str, owner_id: Optional[str]) -> bool:
    query = {**visible_to(project_api_id, owner_id), "status": "ready"}
    return await documents_collection.find_one(query, {"_id": 1}) is not None


async def _remove(query: Dict[str, Any]) -> bool:
    # The document goes first: search ignores chunks without a ready document.
    removed = await documents_collection.find_one_and_delete(query)
    if removed is None:
        return False
    await chunks_collection.delete_many({"document_id": removed["document_id"]})
    return True


async def _fail(document_id: str, message: str) -> None:
    await documents_collection.update_one(
        {"document_id": document_id, "status": "processing"},
        {"$set": {"status": "failed", "error": message, "chunk_count": 0}},
    )
    await chunks_collection.delete_many({"document_id": document_id})


async def _embed_chunks(
    document: Dict[str, Any], chunks: List[Chunk]
) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """Embed with the first provider that works, or fall back to keywords only.

    A provider outage or a small free quota should not stop an upload that
    keyword search can still serve.
    """
    texts = [contextual_text(document["filename"], c.heading, c.text) for c in chunks]
    embedders = await embeddings.embedders_for_project(document["project_api_id"])
    try:
        for embedder in embedders:
            try:
                return embedder.model, await embedder.embed_documents(texts)
            except embeddings.EmbeddingError as exc:
                logger.warning("Embedding document %s failed: %s", document["document_id"], exc)
    finally:
        for embedder in embedders:
            await embedder.close()
    return None, None


async def _store_chunks(
    document: Dict[str, Any], chunks: List[Chunk], vectors: Optional[np.ndarray]
) -> None:
    await chunks_collection.insert_many(
        [
            {
                "chunk_id": f"{document['document_id']}_{chunk.index}",
                "document_id": document["document_id"],
                "project_api_id": document["project_api_id"],
                "owner_id": document["owner_id"],
                "index": chunk.index,
                "page": chunk.page,
                "heading": chunk.heading,
                "text": chunk.text,
                "embedding": None
                if vectors is None
                else np.asarray(vectors[chunk.index], dtype="<f4").tobytes(),
            }
            for chunk in chunks
        ]
    )


def _clean_filename(filename: str) -> str:
    name = re.split(r"[\\/]", filename or "")[-1]
    name = "".join(char for char in name if char.isprintable()).strip()
    stem, dot, extension = name.rpartition(".")
    if len(name) > MAX_FILENAME_CHARS and dot:
        name = stem[: MAX_FILENAME_CHARS - len(extension) - 1] + dot + extension
    return name[-MAX_FILENAME_CHARS:]


def _duplicate(filename: str) -> DocumentError:
    return DocumentError(
        f'This file has already been uploaded as "{filename}".', code="duplicate_document"
    )
