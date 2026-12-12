"""Sparse Okapi BM25 with a positive Robertson IDF and deterministic ties."""

from __future__ import annotations

import heapq
import math
import re
import unicodedata
from collections import Counter, defaultdict

from ragx.chunk.core import Chunk
from ragx.index.base import SearchHit

_UNIT = re.compile(r"(\d)\s+(?=(?:mm|cm|km|mg|kg|ml|ms|gb|mb|hz|khz|mhz|ghz)\b)")
_WORD = re.compile(r"\w+(?:[-.]\w+)*")


def terms(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in normalized if not unicodedata.combining(c))
    tokens = _WORD.findall(_UNIT.sub(r"\1", folded))
    return tokens + [part for t in tokens if "-" in t or "." in t for part in re.split(r"[-.]", t)]


class BM25Index:
    def __init__(
        self, chunks: list[Chunk] | None = None, *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        if not 0 <= b <= 1 or not math.isfinite(k1) or k1 <= 0:
            raise ValueError("BM25 requires finite k1 > 0 and b in [0, 1]")
        self.k1 = k1
        self.b = b
        self.rebuild(chunks or [])

    def rebuild(self, chunks: list[Chunk]) -> None:
        if len({chunk.id for chunk in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk IDs")
        self._chunks = list(chunks)
        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        lengths = []
        for i, chunk in enumerate(chunks):
            counts = Counter(terms(chunk.text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self._postings[term].append((i, tf))
        average = sum(lengths) / max(len(chunks), 1) or 1.0
        norm = [self.k1 * (1 - self.b + self.b * length / average) for length in lengths]
        for postings in self._postings.values():
            idf = math.log1p((len(chunks) - len(postings) + 0.5) / (len(postings) + 0.5))
            for j, (i, frequency) in enumerate(postings):
                postings[j] = i, idf * frequency * (self.k1 + 1) / (frequency + norm[i])

    def search(self, query: str, k: int) -> list[SearchHit]:
        if not query.strip() or k <= 0:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in dict.fromkeys(terms(query)):
            for i, weight in self._postings.get(term, []):
                scores[i] += weight
        order = heapq.nsmallest(k, scores, key=lambda i: (-scores[i], self._chunks[i].id))
        return [
            SearchHit(chunk=self._chunks[i], score=scores[i], rank=rank)
            for rank, i in enumerate(order, 1)
        ]
