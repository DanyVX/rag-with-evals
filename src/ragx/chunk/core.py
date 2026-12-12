from __future__ import annotations

import re
from collections.abc import Iterator
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, Field

from ragx.chunk.tokenizer import TokenCodec, WhitespaceTokenCodec
from ragx.ingest.models import Document


class ChunkConfig(BaseModel):
    strategy: Literal["fixed", "recursive", "sentence", "structure"] = "fixed"
    size: int = Field(default=256, ge=8)
    overlap: int = Field(default=0, ge=0)
    prepend_section: bool = False


class Chunk(BaseModel):
    id: str
    doc_hash: str
    source: str
    text: str
    position: int
    page: int | None = None
    section: str | None = None
    token_count: int | None = None
    section_path: list[str] = Field(default_factory=list)
    url: str | None = None
    language: str | None = None


def _stable_id(doc_hash: str, position: int, text: str) -> str:
    raw = f"{doc_hash}:{position}:{sha256(text.encode()).hexdigest()}"
    return sha256(raw.encode()).hexdigest()[:24]


def _fixed(text: str, size: int, overlap: int, codec: TokenCodec) -> list[str]:
    offsets = codec.offsets(text)
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    output = []
    start = 0
    while start < len(offsets):
        end = min(len(offsets), start + size)
        # A sliced wordpiece can retokenize into more pieces at the new start.
        while end > start:
            left = offsets[start][0] if start else 0
            right = offsets[end][0] if end < len(offsets) else len(text)
            part = text[left:right].strip()
            if part and len(codec.encode(part)) <= size:
                output.append(part)
                break
            end -= 1
        if end == start:
            raise ValueError("A single source token cannot fit the chunk size")
        if end == len(offsets):
            break
        start = max(start + 1, end - overlap)
    return output


def _sentences(text: str) -> list[str]:
    return [
        sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if sentence.strip()
    ]


def _logical_blocks(text: str) -> list[str]:
    """Split paragraphs while keeping fenced code blocks and table rows together."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    fence_marker = ""
    backtick_fence = chr(96) * 3

    def flush() -> None:
        if current:
            block = "\n".join(current).strip()
            if block:
                blocks.append(block)
            current.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if not in_fence and (stripped.startswith(backtick_fence) or stripped.startswith("~~~")):
            flush()
            in_fence = True
            fence_marker = stripped[:3]
            current.append(line)
            continue
        if in_fence:
            current.append(line)
            if stripped.startswith(fence_marker):
                in_fence = False
                flush()
            continue
        if not stripped:
            flush()
            continue
        current.append(line)

    flush()
    return blocks


def _suffix(text: str, overlap: int, codec: TokenCodec) -> str:
    if overlap <= 0:
        return ""
    offsets = codec.offsets(text)
    return text[offsets[-min(overlap, len(offsets))][0] :].strip() if offsets else ""


def _pack_blocks(
    blocks: list[str],
    *,
    size: int,
    overlap: int,
    codec: TokenCodec,
    separator: str,
) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    output: list[str] = []
    current: list[str] = []

    def rendered(parts: list[str]) -> str:
        return separator.join(part for part in parts if part).strip()

    def flush() -> None:
        text = rendered(current)
        if text:
            output.append(text)
        current.clear()

    for block in blocks:
        block = block.strip()
        if not block:
            continue
        block_count = len(codec.encode(block))
        if block_count > size:
            flush()
            sentences = _sentences(block)
            if separator != " " and len(sentences) > 1 and not _protected(block):
                segments = _pack_blocks(
                    sentences, size=size, overlap=overlap, codec=codec, separator=" "
                )
            else:
                segments = _fixed(block, size, overlap, codec)
            output.extend(segment for segment in segments if segment)
            continue

        candidate = rendered(current + [block])
        if current and len(codec.encode(candidate)) > size:
            previous = rendered(current)
            flush()
            carry = _suffix(previous, overlap, codec)
            if carry:
                with_carry = rendered([carry, block])
                if len(codec.encode(with_carry)) <= size:
                    current.extend([carry, block])
                    continue
            current.append(block)
        else:
            current.append(block)

    flush()
    return output


def _protected(block: str) -> bool:
    return block.startswith((chr(96) * 3, "~~~", "|"))


def _sentence_window(text: str, size: int, overlap: int, codec: TokenCodec) -> list[str]:
    sentences = []
    for block in _logical_blocks(text):
        sentences.extend([block] if _protected(block) else _sentences(block))
    return _pack_blocks(
        sentences,
        size=size,
        overlap=overlap,
        codec=codec,
        separator=" ",
    )


def _recursive(text: str, size: int, overlap: int, codec: TokenCodec) -> list[str]:
    return _pack_blocks(
        _logical_blocks(text),
        size=size,
        overlap=overlap,
        codec=codec,
        separator="\n\n",
    )


def _sections(document: Document) -> Iterator[tuple[list[str], str]]:
    headings: list[tuple[int, str]] = []
    body: list[str] = []
    fence = ""

    for line in document.text.splitlines():
        marker = line.strip()[:3]
        if marker in {chr(96) * 3, "~~~"}:
            fence = "" if marker == fence else fence or marker
        match = re.match(r"^(#{1,6})\s+(.+)$", line.strip()) if not fence else None
        if match:
            if content := "\n".join(body).strip():
                yield document.section_path + [t for _, t in headings], content
            body.clear()
            level = len(match[1])
            headings = [(n, t) for n, t in headings if n < level]
            headings.append((level, match[2].strip()))
        else:
            body.append(line)
    if content := "\n".join(body).strip():
        yield document.section_path + [t for _, t in headings], content


def _render(
    document: Document, config: ChunkConfig, size: int, codec: TokenCodec
) -> Iterator[tuple[list[str], str]]:
    splitter = {
        "fixed": _fixed,
        "recursive": _recursive,
        "sentence": _sentence_window,
        "structure": _recursive,
    }[config.strategy]
    sections = list(_sections(document))
    if config.strategy != "structure" and not config.prepend_section:
        # Preserve natural headings in non-structural strategies, without injecting extra tokens.
        sections = [(document.section_path, document.text)]
    for path, body in sections:
        prefix = ""
        if config.prepend_section and path:
            # Reserve room for new body tokens even for very long titles.
            title = " > ".join(path)
            available = min(size // 3, size - config.overlap - 1)
            if available > 0:
                offsets = codec.offsets(title)
                if len(offsets) > available:
                    title = title[: offsets[available][0]].strip()
                prefix = title + "\n\n"
        budget = size - len(codec.encode(prefix))
        if budget <= config.overlap:
            raise ValueError("Section prefix leaves no space for new text")
        for part in splitter(body, budget, config.overlap, codec):
            rendered = (prefix + part).strip()
            if rendered and any(c.isalnum() for c in rendered):
                yield path, rendered


def chunk_document(
    document: Document,
    config: ChunkConfig,
    *,
    codec: TokenCodec | None = None,
) -> list[Chunk]:
    if not document.text.strip():
        return []

    codec = codec or WhitespaceTokenCodec()
    size = min(config.size, codec.max_sequence_length)
    if config.overlap >= size:
        raise ValueError(
            f"overlap ({config.overlap}) must be smaller than effective chunk size ({size})"
        )

    chunks: list[Chunk] = []
    for position, (path, text) in enumerate(_render(document, config, size, codec)):
        count = len(codec.encode(text))
        if count > size:
            raise RuntimeError("Chunk exceeds effective token budget")
        chunks.append(
            Chunk(
                id=_stable_id(document.doc_hash, position, text),
                doc_hash=document.doc_hash,
                source=document.source,
                text=text,
                position=position,
                page=document.page,
                section=path[-1] if path else None,
                section_path=path,
                language=document.language,
                url=document.url,
                token_count=count,
            )
        )
    return chunks
