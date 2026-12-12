from __future__ import annotations

import re
import unicodedata

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_SPACES_RE = re.compile(r"[ \t]+")
_MANY_BLANKS_RE = re.compile(r"\n{3,}")
_HYPHEN_LINEBREAK_RE = re.compile(r"(?<=\w)-\n(?=\w)")


def clean_text(text: str) -> str:
    """Apply conservative normalization without rewriting semantic content."""
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks: list[str] = []
    lines: list[str] = []
    fence = ""
    for line in text.splitlines():
        marker = line.lstrip()[:3]
        if fence:
            blocks.append(line)
            if marker == fence:
                fence = ""
        elif marker in {chr(96) * 3, "~~~"}:
            blocks.append(_HYPHEN_LINEBREAK_RE.sub("", "\n".join(lines)))
            lines.clear()
            blocks.append(line)
            fence = marker
        else:
            lines.append(_SPACES_RE.sub(" ", line).strip())
    blocks.append(_HYPHEN_LINEBREAK_RE.sub("", "\n".join(lines)))
    return _MANY_BLANKS_RE.sub("\n\n", "\n".join(blocks).strip())
