from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Protocol

from ragx.models import MODELS, model_file


class TokenCodec(Protocol):
    max_sequence_length: int

    def encode(self, text: str) -> list[str]: ...

    def offsets(self, text: str) -> list[tuple[int, int]]: ...


class WhitespaceTokenCodec:
    """Deterministic offline fixture and BM25 baseline. Preserves source whitespace."""

    def __init__(self, max_sequence_length: int = 100_000) -> None:
        self.max_sequence_length = max_sequence_length

    def encode(self, text: str) -> list[str]:
        return text.split()

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in re.finditer(r"\S+", text)]

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class HuggingFaceTokenCodec:
    """Use original character offsets. Decoding wordpieces changes case and punctuation."""

    def __init__(
        self,
        model_id: str,
        *,
        max_sequence_length: int | None = None,
        root: Path = Path("cache/models"),
        windowed: bool = False,
    ) -> None:
        self.model_id = model_id
        self.tokenizer: Any
        if model_id in MODELS:
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(str(model_file(model_id, "tokenizer.json", root)))
            context = MODELS[model_id].context
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            if not tokenizer.is_fast:
                raise ValueError("A fast tokenizer with character offsets is required")
            self.tokenizer = tokenizer.backend_tokenizer
            context = int(tokenizer.model_max_length)
            if model_id == "sentence-transformers/all-MiniLM-L6-v2":
                context = min(context, 256)
            if context > 1_000_000 or context < 1:
                raise ValueError("Unknown model context. Use a pinned tokenizer.")
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.window_length = context - int(self.tokenizer.num_special_tokens_to_add(False))
        requested = max_sequence_length or self.window_length
        self.max_sequence_length = requested if windowed else min(requested, self.window_length)
        if self.max_sequence_length <= 0:
            raise ValueError("No tokens available after reserving special tokens")

    def encode(self, text: str) -> list[str]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).tokens)

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).offsets)
