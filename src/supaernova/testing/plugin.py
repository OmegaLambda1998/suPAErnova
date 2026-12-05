"""Pytest plugin shared by the suPAErnova and suPAErnova_redux suites.

Load with ``pytest_plugins = ["supaernova.testing.plugin"]`` in a ``conftest.py``.

Provides:
- options ``--update-goldens``, ``--i-verified``, ``--expect``, ``--rtol``, ``--ledger-note``
- CPU forcing (bit-identical runs) unless ``SUPAERNOVA_TEST_GPU`` is set
- the ``check_golden`` fixture (compare a fingerprint to ``<goldens_dir>/<stage>.json``)
- a ledger line appended to ``projects/regression/ledger.jsonl`` at session end

A package's conftest should override the ``goldens_dir`` fixture, and may override
``golden_policy`` (redux requires ``--i-verified`` before goldens are rewritten).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from . import golden, ledger


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("supaernova")
    g.addoption("--update-goldens", action="store_true", help="rewrite golden files")
    g.addoption(
        "--i-verified",
        action="store_true",
        help="the user has verified the change (required to rewrite protected goldens)",
    )
    g.addoption(
        "--expect",
        action="append",
        default=[],
        metavar="STAGE[.KEY]",
        help="mark fingerprint differences under this stage/key as expected (repeatable)",
    )
    g.addoption(
        "--rtol", type=float, default=0.0, help="relative tolerance (0 = exact)"
    )
    g.addoption("--ledger-note", default="", help="free-text note for the ledger entry")
    g.addoption("--no-ledger", action="store_true", help="do not append to the ledger")


def pytest_configure(config: pytest.Config) -> None:
    if not os.environ.get("SUPAERNOVA_TEST_GPU"):
        # Must happen before TensorFlow is imported by any test module
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        os.environ["ROCR_VISIBLE_DEVICES"] = "-1"
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    config._sn_results = []  # type: ignore[attr-defined]  # (tier, name, outcome, info)


@pytest.fixture(scope="session")
def goldens_dir() -> Path:
    raise NotImplementedError("override the `goldens_dir` fixture in conftest.py")


@pytest.fixture(scope="session")
def golden_policy() -> dict[str, Any]:
    return {"require_verified": False}


@pytest.fixture
def check_golden(
    request: pytest.FixtureRequest,
    goldens_dir: Path,
    golden_policy: dict[str, Any],
) -> Callable[..., golden.Comparison | None]:
    config = request.config

    def check(stage: str, values: dict[str, Any]) -> golden.Comparison | None:
        flat = golden.flatten(values)
        path = goldens_dir / f"{stage}.json"
        if config.getoption("--update-goldens"):
            if not config.getoption("--ledger-note"):
                pytest.fail(
                    "--update-goldens needs --ledger-note explaining the change"
                )
            if golden_policy["require_verified"] and not config.getoption(
                "--i-verified"
            ):
                pytest.fail(
                    f"{path} is protected: it is only rewritten after the user has verified "
                    "the change (pass --i-verified)"
                )
            golden.save_golden(path, flat)
            config._sn_results.append(
                ("fingerprint", stage, "updated", {"keys": len(flat)})
            )  # type: ignore[attr-defined]
            return None
        ref = golden.load_golden(path)
        if ref is None:
            pytest.fail(f"no golden for {stage!r} at {path}; run with --update-goldens")
        comp = golden.compare(
            stage,
            ref,
            flat,
            expect=config.getoption("--expect"),
            rtol=config.getoption("--rtol"),
        )
        info = {
            "changed": len(comp.diffs),
            "unexpected": len(comp.unexpected) + len(comp.missing) + len(comp.added),
            "priority": [d.key for d in comp.diffs if d.priority][:20],
        }
        config._sn_results.append(  # type: ignore[attr-defined]
            ("fingerprint", stage, "pass" if comp.ok else "fail", info)
        )
        if comp.diffs and comp.ok:
            import warnings

            warnings.warn(comp.report(), stacklevel=2)
        if not comp.ok:
            pytest.fail(comp.report(), pytrace=False)
        return comp

    return check


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    results = getattr(config, "_sn_results", [])
    if config.getoption("--no-ledger") or not results:
        return
    path = ledger.ledger_path(Path(str(config.rootpath)))
    if path is None:
        return
    entry = ledger.session_meta(
        Path(str(config.rootpath)), list(config.invocation_params.args)
    )
    entry["package"] = config.rootpath.name
    entry["exit"] = int(exitstatus)
    entry["note"] = config.getoption("--ledger-note")
    entry["results"] = [
        {"tier": t, "name": n, "outcome": o, **i} for t, n, o, i in results
    ]
    ledger.append(path, entry)
