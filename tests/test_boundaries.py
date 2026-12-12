from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragx.chunk.core import ChunkConfig, chunk_document
from ragx.index.bm25 import BM25Index
from ragx.ingest.models import Document


def doc(text: str) -> Document:
    return Document.from_text(source="x.md", media_type="text/markdown", text=text)


@given(count=st.integers(min_value=1, max_value=100), overlap=st.integers(0, 7))
def test_fixed_no_lost_tokens_or_overlap_only_tail(count: int, overlap: int) -> None:
    ids = [str(i) for i in range(count)]
    chunks = chunk_document(doc(" ".join(ids)), ChunkConfig(size=8, overlap=overlap))
    rebuilt = chunks[0].text.split()
    for chunk in chunks[1:]:
        suffix = chunk.text.split()[overlap:]
        assert suffix
        rebuilt.extend(suffix)
    assert rebuilt == ids


@pytest.mark.parametrize("strategy", ["fixed", "structure", "sentence", "recursive"])
def test_prepend_is_bounded_and_keeps_hierarchy(strategy: str) -> None:
    text = "# Top\n## Details\n" + "Body " * 18
    chunks = chunk_document(
        doc(text), ChunkConfig(strategy=strategy, size=12, overlap=2, prepend_section=True)
    )
    assert len(chunks) >= 2
    assert all(c.token_count <= 12 and c.text.startswith("Top > Details") for c in chunks)
    assert all(c.section_path == ["Top", "Details"] for c in chunks)


def test_structural_split_ignores_code_headings_and_preserves_tables() -> None:
    text = "# Heading\n~~~\n# comment\n    work()\n~~~\n\n| first | last |\n| a | b |"
    chunks = chunk_document(doc(text), ChunkConfig(strategy="structure", size=12))
    assert all(c.section == "Heading" for c in chunks)
    assert any("# comment\n    work()" in c.text for c in chunks)
    assert any("| first | last |\n| a | b |" in c.text for c in chunks)


def test_bm25_matches_units_identifiers_and_accents_and_omits_zero_scores() -> None:
    chunks = chunk_document(
        doc("# A\nCafé 5mg ABC-123\n# B\nOther ABC-321"), ChunkConfig(strategy="structure")
    )
    index = BM25Index(chunks)
    for query in ("5 mg", "cafe", "ＡＢＣ-123"):
        assert index.search(query, 100)[0].chunk == chunks[0]
    assert not index.search("unknown", 100)
    assert not index.search(" ", 100)
    assert not index.search("cafe", 0)
    with pytest.raises(ValueError):
        index.rebuild(chunks * 2)
