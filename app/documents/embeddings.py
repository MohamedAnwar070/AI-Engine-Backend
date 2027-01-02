"""Text embeddings through a project's own LLM providers.

Tests replace ``embedders_for_project``; callers reach it through the module
(``embeddings.embedders_for_project``) so that one patch covers them all.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import openai

from app.database import db
from app.services_llm_providers import resolve_providers_for_project, to_runtime_config
from llm.litellm_provider import to_openai_compatible

logger = logging.getLogger(__name__)

DIMENSIONS = 768
MAX_BATCH = 64
EMBEDDING_MODELS = {
    "gemini": "gemini-embedding-2",
    "openai": "text-embedding-3-small",
}
# Cosine similarity below which a passage counts as unrelated. The models use
# different parts of the scale, so there is no single value for all of them.
MIN_SIMILARITY = {
    "gemini-embedding-2": 0.55,
    "text-embedding-3-small": 0.25,
}

_RETRYABLE = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)


class EmbeddingError(Exception):
    """The provider could not produce usable embeddings."""


class Embedder:
    """One embedding model behind an OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: Optional[str] = None,
        client: Any = None,
        backoff_seconds: float = 2.0,
    ) -> None:
        self.model = model
        self.min_similarity = MIN_SIMILARITY.get(model, 0.3)
        self._backoff_seconds = backoff_seconds
        # Retries are done here, where a chat can be given fewer than an upload.
        self._client = client or openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=30.0, max_retries=0
        )

    async def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """One normalised float32 row per text."""
        batches = [
            await self._embed(texts[start : start + MAX_BATCH], attempts=5)
            for start in range(0, len(texts), MAX_BATCH)
        ]
        return np.vstack(batches)

    async def embed_query(self, text: str) -> np.ndarray:
        return (await self._embed([text], attempts=2))[0]

    async def close(self) -> None:
        await self._client.close()

    async def _embed(self, texts: Sequence[str], attempts: int) -> np.ndarray:
        response = await self._request(texts, attempts)
        vectors = [item.embedding for item in response.data or []]
        if len(vectors) != len(texts):
            if len(texts) == 1:
                raise EmbeddingError(f"{self.model} returned no embedding")
            # Some models merge a list of inputs into one vector.
            return np.vstack([await self._embed([text], attempts) for text in texts])
        return _normalise(vectors)

    async def _request(self, texts: Sequence[str], attempts: int) -> Any:
        for attempt in range(1, attempts + 1):
            try:
                return await self._client.embeddings.create(
                    model=self.model,
                    input=list(texts),
                    dimensions=DIMENSIONS,
                    # The SDK asks for base64 by default, which not every
                    # compatible endpoint understands.
                    encoding_format="float",
                )
            except _RETRYABLE as exc:
                out_of_credit = getattr(exc, "code", None) == "insufficient_quota"
                if attempt == attempts or out_of_credit:
                    raise EmbeddingError(f"{self.model}: {type(exc).__name__}") from exc
                await asyncio.sleep(self._backoff_seconds * 2 ** (attempt - 1))
            except openai.OpenAIError as exc:
                raise EmbeddingError(f"{self.model}: {type(exc).__name__}") from exc


def _normalise(vectors: List[List[float]]) -> np.ndarray:
    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError("the provider returned malformed embeddings") from exc
    if matrix.ndim != 2 or matrix.shape[1] != DIMENSIONS:
        raise EmbeddingError(f"expected {DIMENSIONS} dimensions, got shape {matrix.shape}")
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths)) or np.any(lengths == 0):
        raise EmbeddingError("the provider returned an empty embedding")
    return matrix / lengths


def build_embedder(provider_doc: Dict[str, Any]) -> Optional[Embedder]:
    """An embedder for a stored provider, or None if it cannot embed text."""
    config = to_runtime_config(provider_doc)
    provider = str(config["provider"]).lower().strip()
    model = EMBEDDING_MODELS.get(provider)
    bearer = str(config["auth_type"]).lower() == "bearer"
    if not model or not config["api_key"] or not bearer:
        return None
    _, base_url = to_openai_compatible(provider, config["model"], config["base_url"])
    # Providers may be saved with the full chat address as their base URL.
    base_url = re.sub(r"/(chat/completions|responses)/?$", "", base_url or "") or None
    return Embedder(model, api_key=config["api_key"], base_url=base_url)


async def embedders_for_project(project_api_id: str) -> List[Embedder]:
    """Usable embedders in the project's provider order, one for each model.

    An empty list means the project works with keyword search only.
    """
    project = await db["projects"].find_one({"project_api_id": project_api_id})
    embedders: Dict[str, Embedder] = {}
    for provider_doc in await resolve_providers_for_project(project or {}):
        embedder = build_embedder(provider_doc)
        if embedder is None:
            continue
        if embedder.model in embedders:
            await embedder.close()
        else:
            embedders[embedder.model] = embedder
    return list(embedders.values())
