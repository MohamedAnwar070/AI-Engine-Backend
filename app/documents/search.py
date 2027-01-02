"""Hybrid search: keywords (BM25) and meaning (embeddings), joined by rank."""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from app.documents import embeddings
from app.documents.chunking import contextual_text
from app.documents.service import chunks_collection, documents_collection, visible_to
from app.documents.tokenizer import tokenize

logger = logging.getLogger(__name__)

CANDIDATES = 20
RRF_K = 60
MAX_QUERY_CHARS = 2000
KEYWORD_ONLY_NOTICE = (
    "Search by meaning was unavailable, so only passages sharing words with the query were found."
)


class _BM25(BM25Okapi):
    """BM25 whose word weights stay positive.

    The original gives zero or negative weight to words found in half of the
    passages or more, which hides correct answers in small documents.
    """

    def _calc_idf(self, nd: Dict[str, int]) -> None:
        for word, count in nd.items():
            self.idf[word] = math.log(1 + (self.corpus_size - count + 0.5) / (count + 0.5))


async def search(
    project_api_id: str, query: str, owner_id: Optional[str] = None, limit: int = 6
) -> List[Dict[str, Any]]:
    """Best passages from shared documents and the given owner's own.

    Each result has chunk_id, document_id, filename, page, heading, text,
    score, matched_by ("keyword", "vector" or both) and notice, which is set
    when the query could not be embedded and only keywords were used.
    """
    query = query.strip()[:MAX_QUERY_CHARS]
    if not query or limit < 1:
        return []
    visible = visible_to(project_api_id, owner_id)
    documents = {
        document["document_id"]: document
        async for document in documents_collection.find(
            {**visible, "status": "ready"},
            {"_id": 0, "document_id": 1, "filename": 1, "embedding_model": 1},
        )
    }
    if not documents:
        return []

    models = {d["embedding_model"] for d in documents.values() if d["embedding_model"]}
    query_vectors, embedding_failed = await _embed_query(project_api_id, query, models)
    fields = {"_id": 0, "chunk_id": 1, "document_id": 1, "page": 1, "heading": 1, "text": 1}
    if query_vectors:
        fields["embedding"] = 1
    # The owner filter is repeated here so that this query is safe on its own.
    chunks = await chunks_collection.find(
        {**visible, "document_id": {"$in": list(documents)}}, fields
    ).to_list(None)

    ranked = await asyncio.to_thread(_rank, query, chunks, documents, query_vectors)
    return [
        {
            "chunk_id": chunks[position]["chunk_id"],
            "document_id": chunks[position]["document_id"],
            "filename": documents[chunks[position]["document_id"]]["filename"],
            "page": chunks[position]["page"],
            "heading": chunks[position]["heading"],
            "text": chunks[position]["text"],
            "score": score,
            "matched_by": matched_by,
            "notice": KEYWORD_ONLY_NOTICE if embedding_failed else None,
        }
        for position, score, matched_by in ranked[:limit]
    ]


async def _embed_query(
    project_api_id: str, query: str, models: Set[str]
) -> Tuple[Dict[str, Tuple[np.ndarray, float]], bool]:
    """Query vector and minimum similarity for each model the documents use.

    The second value is True when some documents have vectors that could not be
    searched, because of an error or because the provider was removed.
    """
    vectors: Dict[str, Tuple[np.ndarray, float]] = {}
    if not models:
        return vectors, False
    try:
        embedders = await embeddings.embedders_for_project(project_api_id)
    except Exception:
        logger.exception("Could not load embedding providers for %s", project_api_id)
        return vectors, True
    for embedder in embedders:
        try:
            if embedder.model in models:
                vector = await embedder.embed_query(query)
                vectors[embedder.model] = (vector, embedder.min_similarity)
        except Exception as exc:
            logger.warning("Embedding a query with %s failed: %s", embedder.model, exc)
        finally:
            await embedder.close()
    return vectors, set(vectors) != models


def _rank(
    query: str,
    chunks: List[Dict[str, Any]],
    documents: Dict[str, Dict[str, Any]],
    query_vectors: Dict[str, Tuple[np.ndarray, float]],
) -> List[Tuple[int, float, List[str]]]:
    """(chunk position, score, matched_by), best first."""
    rankings = [("keyword", _keyword_ranking(query, chunks, documents))]
    # Similarities from different models are not comparable, so each model gets
    # its own ranking and only the ranks are combined.
    for model, (vector, minimum) in query_vectors.items():
        positions = [
            position
            for position, chunk in enumerate(chunks)
            if chunk.get("embedding")
            and documents[chunk["document_id"]]["embedding_model"] == model
        ]
        rankings.append(("vector", _vector_ranking(vector, minimum, chunks, positions)))

    scores: Dict[int, float] = {}
    methods: Dict[int, List[str]] = {}
    for method, ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] = scores.get(position, 0.0) + 1 / (RRF_K + rank)
            methods.setdefault(position, []).append(method)
    order = sorted(scores, key=lambda position: (-scores[position], position))
    return [(position, scores[position], methods[position]) for position in order]


def _keyword_ranking(
    query: str, chunks: List[Dict[str, Any]], documents: Dict[str, Dict[str, Any]]
) -> List[int]:
    words = list(dict.fromkeys(tokenize(query)))
    corpus = [
        tokenize(
            contextual_text(
                documents[chunk["document_id"]]["filename"], chunk["heading"], chunk["text"]
            )
        )
        for chunk in chunks
    ]
    if not words or not any(corpus):
        return []
    scores = _BM25(corpus).get_scores(words)
    best = np.argsort(-scores, kind="stable")[:CANDIDATES]
    return [int(position) for position in best if scores[position] > 0]


def _vector_ranking(
    query_vector: np.ndarray,
    minimum: float,
    chunks: List[Dict[str, Any]],
    positions: List[int],
) -> List[int]:
    if not positions:
        return []
    matrix = np.frombuffer(
        b"".join(chunks[position]["embedding"] for position in positions), dtype="<f4"
    ).reshape(len(positions), -1)
    # Both sides are normalised, so the dot product is the cosine similarity.
    similarities = matrix @ query_vector
    best = np.argsort(-similarities, kind="stable")[:CANDIDATES]
    return [positions[i] for i in best if similarities[i] >= minimum]
