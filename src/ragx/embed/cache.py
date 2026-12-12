from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np

from ragx.embed.base import Embedder, Vectors


def embedding_cache_key(model_id: str, preprocess_version: str, text: str) -> str:
    return hashlib.sha256("\0".join((model_id, preprocess_version, text)).encode()).hexdigest()


class EmbeddingCache:
    """Bounded, persistent FIFO cache of document vectors. Query text bypasses this cache."""

    def __init__(self, path: str | Path, *, max_entries: int = 100_000) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    dimension INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )"""
            )
            self._trim(conn)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10)) as conn, conn:
            yield conn

    def _trim(self, conn: sqlite3.Connection) -> None:
        excess = (
            int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]) - self.max_entries
        )
        if excess > 0:
            conn.execute(
                "DELETE FROM embeddings WHERE rowid IN "
                "(SELECT rowid FROM embeddings ORDER BY rowid LIMIT ?)",
                (excess,),
            )

    def get_many(self, keys: list[str]) -> dict[str, Vectors]:
        found: dict[str, Vectors] = {}
        with self._connect() as conn:
            for start in range(0, len(keys), 500):
                batch = keys[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                for key, size, data in conn.execute(
                    f"SELECT cache_key, dimension, vector FROM embeddings WHERE cache_key IN ({placeholders})",
                    batch,
                ):
                    if len(data) != size * 4 or size < 1:
                        raise RuntimeError("Embedding cache row has invalid dimensionality")
                    vector = np.frombuffer(data, dtype="<f4").astype(np.float32)
                    if not np.isfinite(vector).all():
                        raise RuntimeError("Embedding cache row is non-finite")
                    found[key] = vector
        return found

    def get(self, key: str) -> Vectors | None:
        return self.get_many([key]).get(key)

    def put_many(self, entries: dict[str, Vectors]) -> None:
        if not entries:
            return
        rows = []
        for key, item in entries.items():
            vector = np.asarray(item, dtype="<f4")
            if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                raise ValueError("Expected a finite, nonempty embedding vector")
            rows.append((key, len(vector), vector.tobytes()))
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings(cache_key, dimension, vector) VALUES (?, ?, ?)",
                rows,
            )
            self._trim(conn)

    def put(self, key: str, vector: Vectors) -> None:
        self.put_many({key: vector})

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])


class CachedEmbedder:
    def __init__(
        self,
        base: Embedder,
        cache: EmbeddingCache,
        *,
        preprocess_version: str = "v1",
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.base = base
        self.cache = cache
        self.batch_size = batch_size
        self.preprocess_version = preprocess_version
        self.model_id = base.model_id
        self.max_sequence_length = base.max_sequence_length

    def tokenize(self, text: str) -> list[str]:
        return self.base.tokenize(text)

    def encode(self, texts: list[str]) -> Vectors:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        keys = [embedding_cache_key(self.model_id, self.preprocess_version, text) for text in texts]
        unique = dict(zip(keys, texts, strict=True))
        found = self.cache.get_many(list(unique))
        missing = [key for key in unique if key not in found]
        start, size = 0, self.batch_size
        while start < len(missing):
            batch = missing[start : start + size]
            try:
                generated = self.base.encode([unique[key] for key in batch])
            except (MemoryError, RuntimeError) as error:
                if len(batch) == 1 or (
                    not isinstance(error, MemoryError) and "out of memory" not in str(error).lower()
                ):
                    raise
                size = max(1, len(batch) // 2)
                logging.getLogger(__name__).warning(
                    "embedding_batch_reduced", extra={"batch": size}
                )
                continue
            if generated.ndim != 2 or len(generated) != len(batch):
                raise ValueError("Embedder returned the wrong number or shape of vectors")
            items = dict(zip(batch, generated, strict=True))
            self.cache.put_many(items)
            found.update(items)
            start += len(batch)
        if len({len(vector) for vector in found.values()}) != 1:
            raise RuntimeError("Embedding cache contains mixed vector dimensions")
        return np.vstack([found[key] for key in keys]).astype(np.float32)
