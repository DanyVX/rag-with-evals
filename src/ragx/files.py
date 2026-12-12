"""Shared atomic publication and integrity checks for local artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, cast

import httpx
from filelock import FileLock

MAX_DOWNLOAD = 499_000_000


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fingerprint(value: object) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


@contextmanager
def atomic_file(path: Path) -> Iterator[BinaryIO]:
    """Replace one file only after writing and flushing the complete new contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield cast(BinaryIO, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_lines(path: Path, rows: Iterable[str]) -> None:
    with atomic_file(path) as output:
        for line in rows:
            output.write((line + "\n").encode("utf-8"))


def write_json(path: Path, value: object) -> None:
    write_lines(path, [json.dumps(value, indent=2, sort_keys=True, allow_nan=False)])


def download(url: str, target: Path, sha256: str, *, retries: int = 3) -> None:
    """Only publish verified HTTPS downloads. Keep mismatched local files for inspection."""
    if not url.startswith("https://") or retries < 1:
        raise ValueError("Expected an HTTPS URL and a positive attempt count")
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=120):
        if target.exists():
            if digest(target) != sha256:
                raise ValueError(f"Checksum mismatch at {target}. Move the file aside and retry.")
            return
        for attempt in range(retries):
            try:
                with httpx.stream(
                    "GET",
                    url,
                    follow_redirects=True,
                    timeout=120,
                    headers={"User-Agent": "rag-with-evals/0.1", "Accept-Encoding": "identity"},
                ) as response:
                    response.raise_for_status()
                    if response.url.scheme != "https":
                        raise ValueError("Insecure download redirect")
                    if int(response.headers.get("content-length", 0)) > MAX_DOWNLOAD:
                        raise ValueError("Download exceeds size limit")
                    hasher = hashlib.sha256()
                    with atomic_file(target) as output:
                        for block in response.iter_bytes(1024 * 1024):
                            if output.tell() + len(block) > MAX_DOWNLOAD:
                                raise ValueError("Download exceeds size limit")
                            output.write(block)
                            hasher.update(block)
                        if hasher.hexdigest() != sha256:
                            raise ValueError(f"Checksum mismatch for {target.name}")
                    return
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code < 500
                    or attempt + 1 == retries
                ):
                    raise RuntimeError(f"Download failed for {target.name}") from None
                time.sleep(2**attempt)
