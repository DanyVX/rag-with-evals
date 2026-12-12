"""Fetch immutable inputs and unpack just the pages used for measurement."""

from __future__ import annotations

import argparse
import json
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from ragx.files import digest, download, write_json

MAX_EXPANDED = 400_000_000


def extract_html(source: Path, target: Path) -> int:
    """Do not count Sphinx's duplicate reStructuredText sources, images or indexes."""
    marker = target / ".ragx.json"
    sha = digest(source)
    if target.exists():
        if marker.is_file():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            actual = {
                p.relative_to(target).as_posix(): digest(p)
                for p in target.rglob("*")
                if p.is_file() and p != marker
            }
            if actual and saved == {"archive": sha, "files": actual}:
                return len(actual)
        raise ValueError(f"Found an unverified extraction at {target}. Move it aside first.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staging = Path(tmp) / "pages"
        total = 0
        files: dict[str, str] = {}
        with tarfile.open(source, "r:bz2") as archive:
            for item in archive:
                path = PurePosixPath(item.name)
                if path.suffix != ".html":
                    continue
                if (
                    not item.isfile()
                    or path.is_absolute()
                    or ".." in path.parts
                    or "\\" in item.name
                    or ":" in item.name
                    or len(path.parts) < 2
                    or path.parts[0] != target.name
                ):
                    raise ValueError("Unexpected HTML archive member")
                relative = PurePosixPath(*path.parts[1:])
                if relative.parts[0].startswith("_") or relative.name in {
                    "search.html",
                    "genindex.html",
                    "py-modindex.html",
                }:
                    continue
                total += item.size
                if total > MAX_EXPANDED:
                    raise ValueError("Expanded corpus exceeds size limit")
                output = staging / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                data = archive.extractfile(item)
                if data is None:
                    raise ValueError("Missing HTML member")
                with data, output.open("xb") as stream:
                    stream.write(data.read())
                files[str(relative)] = digest(output)
        if not files:
            raise ValueError("Archive contains no documentation pages")
        write_json(staging / marker.name, {"archive": sha, "files": files})
        staging.rename(target)
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "corpus" / "checksums.json"
    for filename, spec in json.loads(manifest.read_text(encoding="utf-8")).items():
        path = args.root / filename
        download(spec["url"], path, spec["sha256"])
        print(f"Verified {path.name}")
        if filename.endswith(".tar.bz2"):
            count = extract_html(path, path.with_name(path.name.removesuffix(".tar.bz2")))
            print(f"Verified {count} HTML pages")


if __name__ == "__main__":
    main()
