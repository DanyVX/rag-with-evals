"""Run repository checks using the current project virtual environment."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Skip online audit and build")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "17"})
    python = sys.executable
    uv = shutil.which("uv")
    for cmd in (
        [python, "-m", "ruff", "check", "."],
        [python, "-m", "ruff", "format", "--check", "."],
        [python, "-m", "mypy"],
        [python, "-m", "pytest"],
        [python, "bench/smoke.py"],
        [python, "-m", "pre_commit", "run", "detect-secrets", "--all-files"],
    ):
        subprocess.run(cmd, env=env, check=True)
    if not args.offline:
        subprocess.run(
            [python, "-m", "pip_audit", "--skip-editable", "--progress-spinner", "off"], check=True
        )
        if not uv:
            raise SystemExit("Install uv to build the distribution")
        subprocess.run([uv, "build", "--no-sources"], check=True)


if __name__ == "__main__":
    main()
