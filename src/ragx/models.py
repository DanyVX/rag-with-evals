"""Model files pinned by revision and SHA-256. Network use is always explicit."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from ragx.files import digest, download


class ModelSpec(BaseModel):
    repo: str
    revision: str
    files: dict[str, str]
    context: int

    @property
    def identity(self) -> str:
        return f"{self.repo}@{self.revision}"


MODELS = {
    name: ModelSpec.model_validate(spec)
    for name, spec in json.loads(Path(__file__).with_suffix(".json").read_bytes()).items()
}


def fetch_model(
    name: str, root: Path = Path("cache/models"), *, tokenizer_only: bool = False
) -> None:
    spec = MODELS[name]
    for filename, sha in spec.files.items():
        if not tokenizer_only or filename == "tokenizer.json":
            url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{filename}"
            download(url, root / name / filename, sha)


@lru_cache(maxsize=64)
def _checked(path: Path, sha: str, modified: int, size: int) -> Path:
    if digest(path) != sha:
        raise ValueError(f"Corrupt model file {path.name}. Remove it and rerun ragx models.")
    return path


def model_file(name: str, suffix: str, root: Path = Path("cache/models")) -> Path:
    spec = MODELS[name]
    filename, sha = next((p, s) for p, s in spec.files.items() if p.endswith(suffix))
    path = (root / name / filename).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} files. Run 'ragx models {name}' first.")
    info = path.stat()
    return _checked(path, sha, info.st_mtime_ns, info.st_size)
