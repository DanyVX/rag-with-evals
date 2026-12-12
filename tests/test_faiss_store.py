from pathlib import Path

import numpy as np
import pytest

from ragx.chunk.core import Chunk
from ragx.index.faiss_sqlite import FaissSQLiteStore


def chunk(cid: str, text: str) -> Chunk:
    return Chunk(
        id=cid,
        doc_hash="doc",
        source="source.txt",
        text=text,
        position=0,
    )


def test_store_matches_indexed_chunks(tmp_path: Path) -> None:
    chunks = [chunk("a", "alpha"), chunk("b", "beta")]
    store = FaissSQLiteStore(tmp_path / "index", "model-a")
    store.add(chunks, np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
    assert store.matches_chunks(chunks)
    assert not store.matches_chunks([chunks[0]])
    assert not store.matches_chunks([chunk("a", "alpha"), chunk("c", "gamma")])


def test_embedding_model_change_is_refused(tmp_path: Path) -> None:
    store = FaissSQLiteStore(tmp_path / "index", "model-a")
    store.add([chunk("a", "alpha")], np.asarray([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="embedding model changed"):
        FaissSQLiteStore(tmp_path / "index", "model-b")


def test_tied_vectors_content_hash_and_snapshot_isolation(tmp_path: Path) -> None:
    store = FaissSQLiteStore(tmp_path, "one")
    vectors = np.array([[2, 0]] * 4, dtype=np.float32)
    chunks = [chunk(key, "value") for key in "dcba"]
    store.add(chunks, vectors)
    assert vectors[0, 0] == 2
    assert store.search(vectors[0], 1)[0].chunk.id == "a"
    assert len(store.search(vectors[0], 99)) == 4
    assert store.matches_chunks(chunks[::-1])
    chunks[0].text = "changed"
    assert not store.matches_chunks(chunks)
    second = FaissSQLiteStore(tmp_path, "one")
    assert second.size() == 4
    with pytest.raises(ValueError, match="preprocessing"):
        FaissSQLiteStore(tmp_path, "one", preprocess_version="two")
    rebuild = FaissSQLiteStore(tmp_path, "two", rebuild=True)
    rebuild.add([chunk("z", "new")], vectors[:1])
    assert second.search(vectors[0], 1)[0].chunk.id == "a"
    assert FaissSQLiteStore(tmp_path, "two").chunk_ids() == ["z"]
    with pytest.raises(RuntimeError, match="concurrently"):
        second.add([chunk("b2", "stale")], vectors[:1])


def test_invalid_add_and_interrupted_write_preserve_index(tmp_path: Path) -> None:
    import sqlite3

    store = FaissSQLiteStore(tmp_path, "model")
    vectors = np.array([[1, 0]], dtype=np.float32)
    store.add([chunk("a", "text")], vectors)
    for bad in ([[0, 0]], [[1, 0, 1]], [[0, np.nan]], [1]):
        with pytest.raises(ValueError):
            store.add([chunk("b", "other")], np.array(bad, dtype=np.float32))
    with pytest.raises(ValueError, match="unique"):
        store.add([chunk("a", "duplicate")], vectors)
    db = sqlite3.connect(store.db_path)
    db.execute(
        "CREATE TRIGGER crash BEFORE INSERT ON points BEGIN SELECT RAISE(ABORT, 'crash'); END"
    )
    db.close()
    with pytest.raises(sqlite3.IntegrityError):
        store.add([chunk("b", "other")], vectors)
    assert FaissSQLiteStore(tmp_path, "model").chunk_ids() == ["a"]


def test_reopen_detects_tampering(tmp_path: Path) -> None:
    import sqlite3

    store = FaissSQLiteStore(tmp_path, "model")
    store.add([chunk("a", "text")], np.eye(2, dtype=np.float32)[:1])
    db = sqlite3.connect(store.db_path)
    db.execute("UPDATE points SET vector = ?", (np.eye(2, dtype=np.float32)[1].tobytes(),))
    db.commit()
    db.close()
    with pytest.raises(RuntimeError, match="checksum"):
        FaissSQLiteStore(tmp_path, "model")
