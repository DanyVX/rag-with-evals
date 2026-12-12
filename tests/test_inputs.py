from __future__ import annotations

import io
import tarfile
from pathlib import Path

import httpx
import pytest

from ragx.files import atomic_file, digest, download
from ragx.models import MODELS
from scripts.download_corpus import extract_html


def test_verified_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake(method, url, **kwargs):
        calls.append(url)
        return httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"abc"))
        ).stream(method, url)

    monkeypatch.setattr(httpx, "stream", fake)
    path = tmp_path / "file"
    url = "https://example.org/file"
    with pytest.raises(ValueError, match="Checksum"):
        download(url, path, "bad")
    assert not path.exists()
    sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    download(url, path, sha)
    download(url, path, sha)
    assert len(calls) == 2
    assert digest(path) == sha
    with pytest.raises(ValueError, match="Move"):
        download(url, path, "bad")
    with pytest.raises(ValueError, match="HTTPS"):
        download("http://example.org", path, sha)


def test_failed_publish_retains_previous_file(tmp_path: Path) -> None:
    target = tmp_path / "file"
    target.write_bytes(b"old")
    with pytest.raises(RuntimeError), atomic_file(target) as stream:
        stream.write(b"new")
        raise RuntimeError
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def archive_at(path: Path, member: str) -> Path:
    with tarfile.open(path, "w:bz2") as tar:
        for name in (member, "docs/_sources/intro.txt", "docs/search.html"):
            item = tarfile.TarInfo(name)
            item.size = 3
            tar.addfile(item, io.BytesIO(b"abc"))
    return path


def test_extraction_is_selective_and_checks_existing_assets(tmp_path: Path) -> None:
    archive = archive_at(tmp_path / "test", "docs/lib/intro.html")
    target = tmp_path / "docs"
    assert extract_html(archive, target) == extract_html(archive, target) == 1
    assert not (target / "_sources").exists()
    assert not (target / "search.html").exists()
    (target / "lib" / "intro.html").write_bytes(b"edit")
    with pytest.raises(ValueError, match="unverified"):
        extract_html(archive, target)


def test_extraction_refuses_unexpected_members(tmp_path: Path) -> None:
    archive = archive_at(tmp_path / "test", "docs/../other.html")
    with pytest.raises(ValueError, match="Unexpected"):
        extract_html(archive, tmp_path / "docs")
    assert not (tmp_path / "other.html").exists()


def test_manifest_is_pinned() -> None:
    for model in MODELS.values():
        assert len(model.revision) == 40
        assert all(len(sha) == 64 for sha in model.files.values())
        assert "tokenizer.json" in model.files
