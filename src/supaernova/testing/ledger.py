"""Append-only ledger of test sessions (`projects/regression/ledger.jsonl` in redux)."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def repo_state(repo: Path) -> dict[str, Any]:
    return {
        "hash": _git(repo, "rev-parse", "--short", "HEAD") or None,
        "branch": _git(repo, "branch", "--show-current") or None,
        "dirty": bool(_git(repo, "status", "--porcelain")),
        "diff_stat": _git(repo, "diff", "--stat").splitlines()[-1:] or [],
    }


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in (
        "tensorflow",
        "tensorflow_rocm",
        "tensorflow_probability",
        "tf_keras",
        "numpy",
    ):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def find_workspace(start: Path) -> Path | None:
    """The `SNPAE` workspace containing both repos, if `start` is inside it."""
    for parent in [start, *start.parents]:
        if (parent / "suPAErnova").is_dir() and (parent / "suPAErnova_redux").is_dir():
            return parent
    return None


def ledger_path(start: Path) -> Path | None:
    ws = find_workspace(start.resolve())
    if ws is None:
        return None
    path = ws / "suPAErnova_redux" / "projects" / "regression" / "ledger.jsonl"
    return path if path.parent.is_dir() else None


def session_meta(start: Path, args: list[str]) -> dict[str, Any]:
    ws = find_workspace(start.resolve())
    meta: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "versions": versions(),
        "args": args,
    }
    if ws is not None:
        meta["suPAErnova"] = repo_state(ws / "suPAErnova")
        meta["redux"] = repo_state(ws / "suPAErnova_redux")
    return meta


def append(path: Path, entry: dict[str, Any]) -> None:
    with path.open("a") as io:
        io.write(json.dumps(entry, sort_keys=True) + "\n")


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
