"""Local-only run identity, without account names, paths, hostnames or environment values."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import psutil

from ragx.files import digest, fingerprint

ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, encoding="utf-8", timeout=5, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_checksum() -> str:
    roots = (ROOT / "src" / "ragx", ROOT / "scripts", ROOT / "eval", ROOT / "bench")
    files = [
        path
        for root in roots
        for path in root.rglob("*")
        if path.is_file() and path.suffix in {".py", ".json"} and "review" not in path.parts
    ]
    return fingerprint({p.relative_to(ROOT).as_posix(): digest(p) for p in files})


def environment(seed: int) -> dict[str, Any]:
    libraries = {}
    for name in (
        "rag-with-evals",
        "faiss-cpu",
        "numpy",
        "pydantic",
        "scipy",
        "tokenizers",
        "onnxruntime",
        "pdfminer-six",
        "beautifulsoup4",
        "httpx",
        "matplotlib",
        "sentence-transformers",
        "transformers",
        "torch",
    ):
        try:
            libraries[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    status = _git(
        "status",
        "--porcelain",
        "--",
        "src",
        "scripts",
        "eval",
        "bench",
        "uv.lock",
        "pyproject.toml",
    )
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "dirty_code": None if status is None else bool(status),
        "source_sha256": source_checksum(),
        "lock_sha256": digest(ROOT / "uv.lock") if (ROOT / "uv.lock").exists() else None,
        "os": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "libraries": libraries,
        "hardware": {
            "architecture": platform.machine(),
            "cpu": platform.processor() or platform.machine(),
            "logical_cores": os.cpu_count(),
            "physical_cores": psutil.cpu_count(logical=False),
            "ram_bytes": psutil.virtual_memory().total,
        },
        "seed": seed,
    }
