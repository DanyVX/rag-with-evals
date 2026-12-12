from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup, Comment, Tag
from pdfminer.high_level import extract_pages
from pdfminer.layout import LTPage, LTTextContainer

from ragx.ingest.clean import clean_text
from ragx.ingest.models import Document
from ragx.ingest.quality import looks_like_broken_table, probable_language

_TEXT_SUFFIXES = {".txt": "text/plain", ".md": "text/markdown"}
_EXTREMELY_LONG_CHARS = 2_000_000
_VERY_LONG_LINE_CHARS = 20_000
_HIDDEN = re.compile(
    r"(?:^|;)(?:display:none|visibility:hidden|opacity:0(?:\.0+)?|font-size:0(?:px)?"
    r"|color:(?:white|transparent|#fff(?:fff)?|rgb\(255,255,255\)))(?:!important)?(?:;|$)"
)
_NOISE = re.compile(
    r"(?:^|[\s_-])(?:cookies?|consent|navbar|sidebar|sphinxsidebar|related|headerlink)(?:$|[\s_-])",
    re.I,
)
logger = logging.getLogger(__name__)


class UnsupportedDocumentError(ValueError):
    pass


def _quality_metadata(raw: str, cleaned: str) -> tuple[str, list[str]]:
    warnings: list[str] = []
    if "\ufffd" in raw:
        warnings.append("encoding_replacement_character")
    if not cleaned:
        warnings.append("empty_document")
        logger.warning("empty_document")
    if len(cleaned) > _EXTREMELY_LONG_CHARS:
        warnings.append("extremely_long_document")
    if any(len(line) > _VERY_LONG_LINE_CHARS for line in cleaned.splitlines()):
        warnings.append("very_long_line")
    if looks_like_broken_table(cleaned):
        warnings.append("possible_broken_table")
    language = probable_language(cleaned)
    if language == "non_latin_or_mixed":
        warnings.append("non_english_or_mixed")
    return language, warnings


def _load_text(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw)
    language, warnings = _quality_metadata(raw, cleaned)
    return Document.from_text(
        source=path,
        text=cleaned,
        media_type=_TEXT_SUFFIXES[path.suffix.lower()],
        language=language,
        warnings=warnings,
    )


def _hidden(style: str) -> bool:
    return _HIDDEN.search(re.sub(r"\s+", "", style.lower())) is not None


def _remove_hidden(soup: BeautifulSoup) -> None:
    # Support simple local selectors only. Rendering arbitrary CSS and JS is out of scope.
    for stylesheet in soup.find_all("style"):
        for selector, rules in re.findall(r"([^{}]+)\{([^{}]+)\}", stylesheet.get_text()):
            if _hidden(rules):
                for name in selector.split(","):
                    if re.fullmatch(r"[.#][a-zA-Z_][\w-]*", name.strip()):
                        for node in soup.select(name.strip()):
                            node.decompose()
    for comment in soup.find_all(string=lambda value: isinstance(value, Comment)):
        comment.extract()
    for tag in list(soup.find_all(True)):
        if tag.parent is None:
            continue
        labels = f"{tag.get('id', '')} {' '.join(tag.get_attribute_list('class')) if tag.has_attr('class') else ''}"
        if (
            tag.name
            in {
                "head",
                "style",
                "script",
                "nav",
                "aside",
                "footer",
                "noscript",
                "template",
                "iframe",
                "form",
                "svg",
            }
            or tag.has_attr("hidden")
            or tag.get("aria-hidden") == "true"
            or tag.get("role") in ("navigation", "banner", "contentinfo")
            or _NOISE.search(labels)
            or _hidden(str(tag.get("style", "")))
            or str(tag.get("color", "")).lower() in {"white", "#fff", "#ffffff"}
        ):
            tag.decompose()


def html_text(raw: str) -> tuple[str, str | None]:
    soup = BeautifulSoup(raw, "html.parser")
    link = soup.find("link", rel="canonical")
    url = str(link.get("href", "")) if isinstance(link, Tag) else ""
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username:
            url = ""
    except ValueError:
        url = ""
    _remove_hidden(soup)
    root = soup.select_one("main, [role=main], article") or soup.body or soup
    for tag in root.find_all("pre"):
        tag.replace_with("\n\n~~~\n" + tag.get_text().strip("\n") + "\n~~~\n\n")
    for table in root.find_all("table"):
        rows: list[str] = []
        for row in table.find_all("tr"):
            cells = [" ".join(c.stripped_strings) for c in row.find_all(["td", "th"])]
            if cells:
                rows.append("| " + " | ".join(cells) + " |")
        table.replace_with("\n\n" + "\n".join(rows) + "\n\n")
    for tag in root.find_all(re.compile(r"^h[1-6]$")):
        tag.replace_with("\n\n" + "#" * int(tag.name[1]) + " " + tag.get_text().strip() + "\n\n")
    for tag in root.find_all(["p", "li", "dd", "dt", "div", "blockquote", "br", "section"]):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return clean_text(root.get_text()), url or None


def _load_html(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8", errors="replace")
    cleaned, url = html_text(raw)
    language, warnings = _quality_metadata(raw, cleaned)
    return Document.from_text(
        source=path,
        text=cleaned,
        media_type="text/html",
        url=url,
        language=language,
        warnings=warnings,
    )


@dataclass(frozen=True)
class Block:
    left: float
    right: float
    top: float
    bottom: float
    text: str

    @property
    def edge(self) -> str | None:
        if self.bottom <= 0.12 or self.top >= 0.88:
            return re.sub(r"\b\d+\b", "#", " ".join(self.text.lower().split()))
        return None


def _blocks(page: LTPage) -> list[Block]:
    return sorted(
        (
            Block(
                b.x0 / page.width,
                b.x1 / page.width,
                1 - b.y1 / page.height,
                1 - b.y0 / page.height,
                b.get_text().strip(),
            )
            for b in page
            if isinstance(b, LTTextContainer) and b.get_text().strip()
        ),
        key=lambda b: (b.top, b.left),
    )


def _reading_order(blocks: list[Block]) -> tuple[str, list[str]]:
    # Full-width content starts a new band. Read each band down the left, then right.
    warnings: list[str] = []
    result: list[Block] = []
    band: list[Block] = []

    def flush() -> None:
        left = [b for b in band if b.left < 0.48]
        right = [b for b in band if b.left >= 0.48]
        if left and right and min(b.top for b in right) < max(b.bottom for b in left):
            warnings.append("two_column_layout_detected")
            result.extend(left + right)
        else:
            result.extend(band)
        band.clear()

    for block in blocks:
        if block.left < 0.48 and block.right > 0.54:
            flush()
            result.append(block)
        else:
            band.append(block)
    flush()
    return "\n".join(b.text for b in result), warnings


def _load_pdf(path: Path) -> list[Document]:
    extracted = [_blocks(p) for p in extract_pages(str(path))]
    edges: Counter[str] = Counter()
    for blocks in extracted:
        edges.update({key for block in blocks if (key := block.edge)})
    threshold = max(2, math.ceil(len(extracted) * 0.60))
    repeated = {key for key, count in edges.items() if count >= threshold}
    pages = []
    for index, blocks in enumerate(extracted, start=1):
        body = [b for b in blocks if b.edge not in repeated]
        raw, warnings = _reading_order(body)
        if not blocks:
            warnings.append("no_text_layer")
            logger.warning("no_text_layer", extra={"page": index})
        if len(body) != len(blocks):
            warnings.append("repeated_header_footer_removed")
        cleaned = clean_text(raw)
        language, quality = _quality_metadata(raw, cleaned)
        pages.append(
            Document.from_text(
                source=path,
                text=cleaned,
                media_type="application/pdf",
                page=index,
                language=language,
                warnings=list(dict.fromkeys(warnings + quality)),
            )
        )
    return pages


def load_document(path: str | Path) -> list[Document]:
    """Load one local file. Retain empty-page diagnostics but never embed empty text."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in _TEXT_SUFFIXES:
        return [_load_text(path)]
    if suffix in {".html", ".htm"}:
        return [_load_html(path)]
    if suffix == ".pdf":
        return _load_pdf(path)
    raise UnsupportedDocumentError(f"Unsupported document type: {suffix or '<none>'}")
