"""FAISS is an in-memory search accelerator over one transactional SQLite snapshot."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ragx.chunk.core import Chunk
from ragx.embed.base import Vectors
from ragx.files import fingerprint
from ragx.index.base import SearchHit, normalized


def chunk_id_hash(chunk_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(chunk_ids)).encode()).hexdigest()


def chunk_digest(chunks: list[Chunk]) -> str:
    hasher = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda c: c.id):
        hasher.update(chunk.model_dump_json().encode())
        hasher.update(b"\n")
    return hasher.hexdigest()


@dataclass(frozen=True)
class _Snapshot:
    chunks: list[Chunk]
    index: Any
    checksum: str
    version: str | None


class FaissSQLiteStore:
    """Stable cosine search. A failed rebuild never invalidates a live reader."""

    def __init__(
        self,
        directory: str | Path,
        embedding_model_id: str,
        *,
        preprocess_version: str = "v1",
        rebuild: bool = False,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.embedding_model_id = embedding_model_id
        self.preprocess_version = preprocess_version
        self.db_path = self.directory / "chunks.sqlite3"
        self._lock = threading.Lock()
        self._snapshot = _Snapshot([], None, chunk_digest([]), None)
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS snapshot (
                id INTEGER PRIMARY KEY CHECK(id = 1), model TEXT NOT NULL,
                preprocessing TEXT NOT NULL, dimension INTEGER NOT NULL, version TEXT NOT NULL
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS points (
                position INTEGER PRIMARY KEY, payload TEXT NOT NULL, vector BLOB NOT NULL
            )""")
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT model, preprocessing, dimension, version FROM snapshot"
            ).fetchone()
            if row is None:
                if not rebuild and (self.directory / "vectors.faiss").exists():
                    raise RuntimeError("Legacy index detected. Rebuild with ragx index.")
                return
            model, preprocessing, dimension, version = row
            if rebuild:
                self._snapshot = _Snapshot([], None, chunk_digest([]), version)
                return
            if model != embedding_model_id or preprocessing != preprocess_version:
                raise ValueError(
                    "embedding model changed or preprocessing differs. Rebuild with ragx index."
                )
            chunks: list[Chunk] = []
            vectors: list[Vectors] = []
            for payload, blob in conn.execute(
                "SELECT payload, vector FROM points ORDER BY position"
            ):
                if len(blob) != 4 * dimension or dimension < 1:
                    raise RuntimeError("Invalid stored dimension. Rebuild with ragx index.")
                chunks.append(Chunk.model_validate_json(payload))
                vectors.append(np.frombuffer(blob, dtype="<f4"))
            if not chunks:
                raise RuntimeError("Empty vector snapshot. Rebuild with ragx index.")
            candidate = self._build(chunks, np.stack(vectors))
            if candidate.version != version:
                raise RuntimeError("Index checksum mismatch. Rebuild with ragx index.")
            self._snapshot = candidate

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        for attempt in range(3):
            try:
                connection = sqlite3.connect(self.db_path, timeout=2)
                break
            except sqlite3.OperationalError as exc:
                if attempt == 2:
                    raise RuntimeError("Vector store unavailable. Check disk access.") from exc
                time.sleep(0.05 * 2**attempt)
        with closing(connection) as conn, conn:
            yield conn

    def _build(self, chunks: list[Chunk], matrix: Vectors) -> _Snapshot:
        if len(chunks) != len(matrix) or len({c.id for c in chunks}) != len(chunks):
            raise ValueError("Need unique chunk IDs and one vector per chunk")
        if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
            raise ValueError("Invalid embedding matrix")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(np.ascontiguousarray(matrix, dtype=np.float32))
        checksum = chunk_digest(chunks)
        version = fingerprint(
            [
                self.embedding_model_id,
                self.preprocess_version,
                checksum,
                [c.id for c in chunks],
                hashlib.sha256(matrix.astype("<f4", copy=False).tobytes()).hexdigest(),
            ]
        )
        return _Snapshot(chunks, index, checksum, version)

    def add(self, chunks: list[Chunk], vectors: Vectors) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have equal length")
        if not chunks:
            return
        with self._lock:
            current = self._snapshot
            matrix = normalized(vectors)
            if current.index is not None:
                if current.index.d != matrix.shape[1]:
                    raise ValueError("embedding dimensionality changed. Reindex required.")
                matrix = np.vstack((current.index.reconstruct_n(0, len(current.chunks)), matrix))
            combined = current.chunks + [c.model_copy(deep=True) for c in chunks]
            candidate = self._build(combined, matrix)
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute("SELECT version FROM snapshot").fetchone()
                if (row[0] if row else None) != current.version:
                    raise RuntimeError("Index changed concurrently. Reload and retry.")
                conn.execute("DELETE FROM points")
                conn.executemany(
                    "INSERT INTO points VALUES (?, ?, ?)",
                    (
                        (i, chunk.model_dump_json(), vec.astype("<f4", copy=False).tobytes())
                        for i, (chunk, vec) in enumerate(zip(combined, matrix, strict=True))
                    ),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO snapshot VALUES (1, ?, ?, ?, ?)",
                    (
                        self.embedding_model_id,
                        self.preprocess_version,
                        matrix.shape[1],
                        candidate.version,
                    ),
                )
            self._snapshot = candidate

    def search(self, query_vector: Vectors, k: int) -> list[SearchHit]:
        snapshot = self._snapshot
        if not snapshot.chunks or k <= 0:
            return []
        query = normalized(query_vector.reshape(1, -1))
        if snapshot.index.d != query.shape[1]:
            raise ValueError("query embedding dimension does not match index")
        # Expand only when the kth score ties the next candidate.
        count = min(k + 1, len(snapshot.chunks))
        while True:
            scores, ids = snapshot.index.search(query, count)
            if count == len(snapshot.chunks) or scores[0, k - 1] != scores[0, -1]:
                break
            count = min(count * 2, len(snapshot.chunks))
        ordered = sorted(
            zip(scores[0], ids[0], strict=True),
            key=lambda pair: (-float(pair[0]), snapshot.chunks[pair[1]].id),
        )
        return [
            SearchHit(chunk=snapshot.chunks[i].model_copy(deep=True), score=float(score), rank=rank)
            for rank, (score, i) in enumerate(ordered[:k], start=1)
        ]

    def size(self) -> int:
        return len(self._snapshot.chunks)

    def chunk_ids(self) -> list[str]:
        return [c.id for c in self._snapshot.chunks]

    def chunk_id_hash(self) -> str:
        return chunk_id_hash(self.chunk_ids())

    def matches_chunks(self, chunks: list[Chunk]) -> bool:
        return self._snapshot.checksum == chunk_digest(chunks)
