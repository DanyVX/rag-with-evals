from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from filelock import FileLock

from ragx.chunk.core import Chunk, ChunkConfig, chunk_document
from ragx.chunk.tokenizer import TokenCodec
from ragx.files import digest, fingerprint, write_lines
from ragx.ingest.dedupe import deduplicate
from ragx.ingest.loaders import load_document
from ragx.ingest.manifest import IngestManifest, changed_sources, load_manifest, save_manifest
from ragx.ingest.models import Document

SUPPORTED_SUFFIXES = {".txt", ".md", ".html", ".htm", ".pdf"}


@dataclass(slots=True)
class IncrementalIngestResult:
    files_seen: int
    changed_files: int
    deleted_files: int
    documents: int
    deduplicated_documents: int
    chunks: int
    reused_chunks: int
    rebuilt_chunks: int
    warnings: dict[str, int] = field(default_factory=dict)


def _chunk_fingerprint(config: ChunkConfig, codec: TokenCodec, tokenizer_id: str) -> str:
    return fingerprint(
        {
            "config": config.model_dump(),
            "tokenizer_id": tokenizer_id,
            "max_sequence_length": codec.max_sequence_length,
        },
    )


def _read_documents(path: Path) -> list[Document]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [Document.model_validate_json(line) for line in source if line.strip()]


def _read_chunks(path: Path) -> list[Chunk]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [Chunk.model_validate_json(line) for line in source if line.strip()]


def incremental_ingest_directory(
    source: str | Path,
    *,
    output_chunks: str | Path,
    document_store: str | Path,
    manifest_path: str | Path,
    config: ChunkConfig,
    codec: TokenCodec,
    tokenizer_id: str,
) -> IncrementalIngestResult:
    source = Path(source)
    output_chunks = Path(output_chunks)
    document_store = Path(document_store)
    manifest_path = Path(manifest_path)
    if not source.is_dir():
        raise NotADirectoryError("Expected a corpus directory")
    paths = [output_chunks, document_store, manifest_path]
    if len({p.resolve() for p in paths}) != 3 or any(
        p.resolve().is_relative_to(source.resolve()) for p in paths
    ):
        raise ValueError("Use three distinct output files outside the corpus directory")
    output_chunks.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output_chunks) + ".lock", timeout=120):
        return _ingest(
            source, output_chunks, document_store, manifest_path, config, codec, tokenizer_id
        )


def _ingest(
    source: Path,
    output_chunks: Path,
    document_store: Path,
    manifest_path: Path,
    config: ChunkConfig,
    codec: TokenCodec,
    tokenizer_id: str,
) -> IncrementalIngestResult:

    files = sorted(
        path
        for path in source.rglob("*")
        if path.suffix.lower() in SUPPORTED_SUFFIXES
        and path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(source.resolve())
    )
    current_hashes = {path.as_posix(): digest(path) for path in files}
    previous = load_manifest(manifest_path)
    changed, deleted = changed_sources(current_hashes, previous)

    intact = (
        previous.version == 3
        and document_store.is_file()
        and digest(document_store) == previous.document_digest
    )
    if not intact:
        changed = set(current_hashes)
    previous_documents = _read_documents(document_store) if intact else []
    retained_documents = [
        document
        for document in previous_documents
        if document.source not in changed and document.source not in deleted
    ]

    new_documents: list[Document] = []
    changed_lookup = {p.as_posix(): p for p in files if p.as_posix() in changed}
    for source_name in sorted(changed_lookup):
        path = changed_lookup[source_name]
        new_documents.extend(load_document(path))
        if digest(path) != current_hashes[source_name]:
            raise RuntimeError("Source changed during ingestion. Retry after writes finish.")

    all_documents = sorted(
        retained_documents + new_documents,
        key=lambda document: (document.source, document.page or 0, document.doc_hash),
    )
    canonical_documents, removed = deduplicate(doc for doc in all_documents if doc.text.strip())

    fingerprint = _chunk_fingerprint(config, codec, tokenizer_id)
    reusable_by_hash: dict[tuple[str, str, int | None], list[Chunk]] = {}
    if (
        intact
        and previous.chunk_config_hash == fingerprint
        and output_chunks.is_file()
        and digest(output_chunks) == previous.chunk_digest
    ):
        for chunk in _read_chunks(output_chunks):
            if chunk.source not in changed:
                key = (chunk.doc_hash, chunk.source, chunk.page)
                reusable_by_hash.setdefault(key, []).append(chunk)

    chunks: list[Chunk] = []
    reused = 0
    rebuilt = 0
    for document in canonical_documents:
        reusable = sorted(
            reusable_by_hash.get((document.doc_hash, document.source, document.page), []),
            key=lambda chunk: chunk.position,
        )
        if reusable:
            chunks.extend(reusable)
            reused += len(reusable)
            continue
        generated = chunk_document(document, config, codec=codec)
        chunks.extend(generated)
        rebuilt += len(generated)

    chunks.sort(key=lambda chunk: (chunk.source, chunk.page or 0, chunk.position, chunk.id))
    # Keep every source so that removing the canonical copy can promote a duplicate.
    # Publish the manifest last. Hash mismatches invalidate an interrupted write.
    if not intact or changed or deleted:
        write_lines(document_store, (doc.model_dump_json() for doc in all_documents))
    write_lines(output_chunks, (chunk.model_dump_json() for chunk in chunks))
    save_manifest(
        IngestManifest(
            files=current_hashes,
            chunk_config_hash=fingerprint,
            document_digest=digest(document_store),
            chunk_digest=digest(output_chunks),
        ),
        manifest_path,
    )

    return IncrementalIngestResult(
        files_seen=len(files),
        changed_files=len(changed),
        deleted_files=len(deleted),
        documents=len(canonical_documents),
        deduplicated_documents=len(removed),
        chunks=len(chunks),
        reused_chunks=reused,
        rebuilt_chunks=rebuilt,
        warnings=dict(Counter(w for doc in all_documents for w in doc.warnings)),
    )
