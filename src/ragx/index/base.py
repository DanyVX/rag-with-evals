from __future__ import annotations

from typing import Protocol

import numpy as np
from pydantic import BaseModel

from ragx.chunk.core import Chunk
from ragx.embed.base import Vectors


def normalized(vectors: Vectors) -> Vectors:
    data = np.array(vectors, dtype=np.float32, copy=True, order="C")
    if data.ndim != 2 or not data.shape[1] or not np.isfinite(data).all():
        raise ValueError("Expected a finite 2D matrix with nonempty vectors")
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Cannot normalize zero or overflowing vectors")
    data /= norms
    return data


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    rank: int = 0


class VectorStore(Protocol):
    embedding_model_id: str

    def add(self, chunks: list[Chunk], vectors: Vectors) -> None: ...

    def search(self, query_vector: Vectors, k: int) -> list[SearchHit]: ...

    def size(self) -> int: ...
