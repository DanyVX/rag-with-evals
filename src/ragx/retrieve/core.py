from __future__ import annotations

from collections import defaultdict

from ragx.embed.base import Embedder
from ragx.index.base import SearchHit, VectorStore
from ragx.index.bm25 import BM25Index


def dense_search(query: str, *, embedder: Embedder, store: VectorStore, k: int) -> list[SearchHit]:
    if not query.strip():
        return []
    vector = embedder.encode([query])[0]
    return store.search(vector, k)


def sparse_search(query: str, *, index: BM25Index, k: int) -> list[SearchHit]:
    return index.search(query, k)


def hybrid_rrf(
    dense: list[SearchHit],
    sparse: list[SearchHit],
    *,
    k: int,
    rrf_k: int = 60,
) -> list[SearchHit]:
    if k <= 0:
        return []
    if rrf_k < 0:
        raise ValueError("RRF smoothing cannot be negative")
    scores: dict[str, float] = defaultdict(float)
    chunks = {}
    best_rank: dict[str, int] = {}
    dense_score: dict[str, float] = {}
    for source_index, hits in enumerate((dense, sparse)):
        seen: set[str] = set()
        for rank, hit in enumerate(hits, 1):
            if hit.chunk.id in seen:
                continue
            seen.add(hit.chunk.id)
            scores[hit.chunk.id] += 1.0 / (rrf_k + rank)
            chunks[hit.chunk.id] = hit.chunk
            best_rank[hit.chunk.id] = min(best_rank.get(hit.chunk.id, rank), rank)
            if source_index == 0:
                dense_score[hit.chunk.id] = hit.score
    ranked = sorted(
        scores,
        key=lambda cid: (
            -scores[cid],
            best_rank[cid],
            -dense_score.get(cid, float("-inf")),
            cid,
        ),
    )[:k]
    return [
        SearchHit(chunk=chunks[cid], score=scores[cid], rank=rank + 1)
        for rank, cid in enumerate(ranked)
    ]
