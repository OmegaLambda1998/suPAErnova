"""Fingerprint summaries and comparison against stored goldens.

A fingerprint is a flat ``{key: float | int | str | bool | None}`` dictionary.
Arrays are summarised by `summarise` (hash, shape, moments) so goldens stay small
and diffs readable. CPU runs are bit-identical for a fixed seed, so comparison is
exact unless an ``rtol`` is given (hash keys are then skipped).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

Scalar = float | int | str | bool | None

# Keys containing these are the "effective weight" quantities: a change here changes
# what the model learns, even if the code change looks like a fix.
PRIORITY = (
    "loss",
    "pairs",
    "grad",
    "aug",
    "drop",
    "mask_frac",
    "penalty",
    "log_prob",
    "log_like",
    "log_prior",
    "phot",
)


def _num(x: Any) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def summarise(arr: Any) -> dict[str, Scalar]:
    """Hash, shape and moments of an array (non-finite values counted, not summed)."""
    a = np.ascontiguousarray(np.asarray(arr))
    if a.dtype.kind in "OUS":
        # Object arrays hold pointers: hash the text, not the bytes
        payload = "\n".join(map(str, a.ravel().tolist())).encode()
    else:
        payload = a.tobytes()
    out: dict[str, Scalar] = {
        "shape": "x".join(map(str, a.shape)) or "scalar",
        "hash": hashlib.sha256(payload).hexdigest()[:16],
    }
    if a.dtype.kind in "fiub" and a.size:
        f = a.astype(np.float64)
        fin = np.isfinite(f)
        out["n_finite"] = int(fin.sum())
        if fin.any():
            v = f[fin]
            out["mean"] = _num(v.mean())
            out["std"] = _num(v.std())
            out["min"] = _num(v.min())
            out["max"] = _num(v.max())
    return out


def flatten(values: dict[str, Any], prefix: str = "") -> dict[str, Scalar]:
    """Flatten nested dicts (and arrays, via `summarise`) to dotted scalar keys."""
    flat: dict[str, Scalar] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten(value, name))
        elif isinstance(value, np.ndarray) or (
            hasattr(value, "numpy") and not np.isscalar(value)
        ):
            arr = value.numpy() if hasattr(value, "numpy") else value
            if np.ndim(arr) == 0:
                flat[name] = _num(arr)
            else:
                flat.update(flatten(summarise(arr), name))
        elif isinstance(value, (np.floating, float)):
            flat[name] = _num(value)
        elif isinstance(value, (np.integer, np.bool_)):
            flat[name] = value.item()
        elif isinstance(value, (list, tuple)):
            flat.update(flatten(summarise(np.asarray(value)), name))
        else:
            flat[name] = value
    return flat


@dataclass
class Diff:
    key: str
    golden: Scalar
    new: Scalar
    rel: float | None
    expected: bool = False

    @property
    def priority(self) -> bool:
        return any(p in self.key for p in PRIORITY)


@dataclass
class Comparison:
    stage: str
    diffs: list[Diff] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)  # in golden, not computed
    added: list[str] = field(default_factory=list)  # computed, not in golden

    @property
    def unexpected(self) -> list[Diff]:
        return [d for d in self.diffs if not d.expected]

    @property
    def ok(self) -> bool:
        return not self.unexpected and not self.missing and not self.added

    def report(self, max_other: int = 12) -> str:
        """Root causes first: changed config options, then effective-weight keys; the many
        downstream statistics that merely follow from a retrained model are capped."""
        cfg = [
            d
            for d in self.diffs
            if ".config." in f".{d.key}" or d.key.startswith("config.")
        ]
        prio = [d for d in self.diffs if d.priority and d not in cfg]
        other = [d for d in self.diffs if d not in cfg and d not in prio]

        def line(d: Diff) -> str:
            tag = "expected  " if d.expected else "UNEXPECTED"
            rel = f"{d.rel:+.3e}" if d.rel is not None else "     n/a"
            star = "*" if d.priority else " "
            return f"  {tag} {star} {d.key}: {d.golden!r} -> {d.new!r} (rel {rel})"

        lines = [
            (
                f"[{self.stage}] fingerprint differs from golden: {len(self.diffs)} keys "
                f"changed ({len(cfg)} config, {len(prio)} effective-weight, {len(other)} other)"
            )
        ]
        if cfg:
            lines.append(" config options changed (likely root cause):")
            lines += [line(d) for d in cfg]
        if prio:
            lines.append(" effective-weight keys (change what the model learns):")
            lines += [line(d) for d in sorted(prio, key=lambda d: (d.expected, d.key))]
        if other:
            lines.append(" other keys (usually downstream of the above):")
            lines += [
                line(d)
                for d in sorted(other, key=lambda d: (d.expected, d.key))[:max_other]
            ]
            if len(other) > max_other:
                lines.append(f"  ... and {len(other) - max_other} more")
        for k in self.missing:
            lines.append(f"  UNEXPECTED   missing from run: {k}")
        for k in self.added:
            lines.append(f"  UNEXPECTED   not in golden:   {k}")
        return "\n".join(lines)


def _expected(key: str, stage: str, expect: list[str]) -> bool:
    for e in expect:
        if (
            e == stage
            or e == key
            or key.startswith(e + ".")
            or f"{stage}.{key}".startswith(e)
        ):
            return True
    return False


def compare(
    stage: str,
    golden: dict[str, Scalar],
    new: dict[str, Scalar],
    *,
    expect: list[str] | None = None,
    rtol: float = 0.0,
) -> Comparison:
    expect = expect or []
    comp = Comparison(stage)
    for key, g in golden.items():
        if key not in new:
            if not _expected(key, stage, expect):
                comp.missing.append(key)
            continue
        n = new[key]
        if rtol > 0 and (key.endswith(".hash") or key == "hash"):
            continue
        same = g == n
        rel = None
        if (
            not same
            and isinstance(g, (int, float))
            and isinstance(n, (int, float))
            and not isinstance(g, bool)
        ):
            denom = max(abs(g), abs(n), 1e-300)
            rel = (n - g) / denom
            if rtol > 0 and abs(rel) <= rtol:
                same = True
        if not same:
            comp.diffs.append(Diff(key, g, n, rel, _expected(key, stage, expect)))
    for key in new:
        if key not in golden and not _expected(key, stage, expect):
            comp.added.append(key)
    return comp


def load_golden(path: Path) -> dict[str, Scalar] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def save_golden(path: Path, values: dict[str, Scalar]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=1, sort_keys=True) + "\n")
