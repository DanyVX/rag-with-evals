from pathlib import Path

import pytest
from reportlab.pdfgen.canvas import Canvas

from ragx.ingest.loaders import UnsupportedDocumentError, load_document


def test_txt_loader(tmp_path: Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text(" hello\n\nworld ", encoding="utf-8")

    docs = load_document(path)

    assert len(docs) == 1
    assert docs[0].text == "hello\n\nworld"
    assert docs[0].doc_hash


def test_markdown_loader(tmp_path: Path) -> None:
    path = tmp_path / "sample.md"
    path.write_text("# Title\nBody", encoding="utf-8")
    docs = load_document(path)
    assert docs[0].media_type == "text/markdown"


def test_html_loader_preserves_heading_structure(tmp_path: Path) -> None:
    path = tmp_path / "sample.html"
    path.write_text(
        "<html><body><nav>menu</nav><h1>Main title</h1><h2>Section</h2>"
        "<p>Useful body text.</p></body></html>",
        encoding="utf-8",
    )
    doc = load_document(path)[0]
    assert "Main title" in doc.text
    assert "Section" in doc.text
    assert "Useful body text" in doc.text
    assert "menu" not in doc.text


def test_encoding_replacement_is_flagged(tmp_path: Path) -> None:
    path = tmp_path / "broken.txt"
    path.write_bytes(b"valid\xfftext")
    doc = load_document(path)[0]
    assert "encoding_replacement_character" in doc.warnings


def test_pdf_without_text_layer_is_flagged(tmp_path: Path) -> None:
    path = tmp_path / "scan.pdf"
    pdf = Canvas(str(path))
    pdf.showPage()
    pdf.save()
    doc = load_document(path)[0]
    assert "no_text_layer" in doc.warnings
    assert "empty_document" in doc.warnings
    assert doc.text == ""


def test_repeated_pdf_header_footer_are_removed(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"
    pdf = Canvas(str(path), pagesize=(600, 800))
    for page_number in range(1, 4):
        pdf.drawString(50, 760, "ACME ANNUAL REPORT 2026")
        pdf.drawString(50, 650, f"Unique body content for page {page_number}.")
        pdf.drawString(50, 40, f"Page {page_number}")
        pdf.showPage()
    pdf.save()

    docs = load_document(path)
    assert len(docs) == 3
    assert all("ACME ANNUAL REPORT 2026" not in doc.text for doc in docs)
    assert all("repeated_header_footer_removed" in doc.warnings for doc in docs)
    assert all("Unique body content" in doc.text for doc in docs)


def test_unsupported_loader(tmp_path: Path) -> None:
    path = tmp_path / "sample.xyz"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(UnsupportedDocumentError):
        load_document(path)


def test_layout_reading_order(tmp_path: Path) -> None:
    path = tmp_path / "columns.pdf"
    pdf = Canvas(str(path), pagesize=(600, 800))
    for x, y, name in [
        (40, 680, "West"),
        (330, 680, "East"),
        (40, 550, "Last left"),
        (330, 550, "Last right"),
    ]:
        pdf.drawString(x, y, name)
    pdf.save()
    (page,) = load_document(path)
    assert "two_column_layout_detected" in page.warnings
    assert page.text.splitlines() == ["West", "Last left", "East", "Last right"]


def test_html_preserves_meaning_and_removes_untrusted_hidden_text(tmp_path: Path) -> None:
    path = tmp_path / "docs.html"
    path.write_text(
        """
        <head><link rel="canonical" href="https://example.org/docs">
        <style>.vanish {display: none !important}</style></head>
        <main><h1>Reference</h1><div id="cookie-banner">not visible</div>
        <p>Read <code>os.path</code> first.</p><!-- not visible -->
        <span style="color: #fff">not visible</span><span class="vanish">not visible</span>
        <div aria-hidden="true">not visible</div><pre>if True:
    print("ok")</pre><table><tr><td>X</td><td>1</td></tr></table></main>
    """,
        encoding="utf-8",
    )
    (page,) = load_document(path)
    assert "not visible" not in page.text
    assert "# Reference" in page.text
    assert "Read os.path first." in page.text
    assert "\n    print" in page.text and "| X | 1 |" in page.text
    assert page.url == "https://example.org/docs"


@pytest.mark.parametrize(
    ("text", "warning"),
    [
        ("", "empty_document"),
        ("读文档", "non_english_or_mixed"),
        ("1 2 3 4 " * 20, "possible_broken_table"),
        ("x" * 20_001, "very_long_line"),
        ("x" * 2_000_001, "extremely_long_document"),
    ],
)
def test_loader_warnings(tmp_path: Path, text: str, warning: str) -> None:
    path = tmp_path / "x.txt"
    path.write_text(text, encoding="utf-8")
    assert warning in load_document(path)[0].warnings
