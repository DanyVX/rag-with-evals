from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from ragx.files import write_json


class ManifestEntry(BaseModel):
    source: str
    content_hash: str


class IngestManifest(BaseModel):
    version: int = 3
    files: dict[str, str]
    chunk_config_hash: str | None = None
    document_digest: str | None = None
    chunk_digest: str | None = None


def load_manifest(path: str | Path) -> IngestManifest:
    path = Path(path)
    if not path.exists():
        return IngestManifest(files={})
    return IngestManifest.model_validate_json(path.read_text(encoding="utf-8"))


def save_manifest(manifest: IngestManifest, path: str | Path) -> None:
    write_json(Path(path), manifest.model_dump())


def changed_sources(current: dict[str, str], previous: IngestManifest) -> tuple[set[str], set[str]]:
    changed = {source for source, digest in current.items() if previous.files.get(source) != digest}
    deleted = set(previous.files) - set(current)
    return changed, deleted
