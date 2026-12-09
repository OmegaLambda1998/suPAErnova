"""Pytest plugin shared by the suPAErnova and suPAErnova_redux suites.

Load with ``pytest_plugins = ["supaernova.testing.plugin"]`` in a ``conftest.py``.

Provides:
- options ``--update-goldens``, ``--i-verified``, ``--expect``, ``--rtol``, ``--ledger-note``
- CPU forcing (bit-identical runs) unless ``SUPAERNOVA_TEST_GPU`` is set. The conftest must hide
  the GPUs before this plugin is imported (see the block in ``tests/conftest.py``); the session
  fixture ``_cpu_only`` fails the run if one is still visible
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
    g.addoption(
        "--dump-fingerprints",
        metavar="DIR",
        default="",
        help="write each stage's flat fingerprint to DIR/<device tag>/<stage>.json instead of "
        "comparing it with a golden (device equivalence: see device_equiv.py). Run with "
        "SUPAERNOVA_TEST_GPU=1 for a GPU, without it for the CPU",
    )
    g.addoption(
        "--device-tag",
        default="",
        help="name of the device for --dump-fingerprints (default: cpu, or gpu with "
        "SUPAERNOVA_TEST_GPU), e.g. amd, nvidia",
    )


def pytest_configure(config: pytest.Config) -> None:
    if not os.environ.get("SUPAERNOVA_TEST_GPU"):
        # Too late on its own (`supaernova._tf` has already enumerated the GPUs when the plugin is
        # imported): the conftest sets these first, and `_cpu_only` checks that it worked
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["HIP_VISIBLE_DEVICES"] = "-1"
        os.environ["ROCR_VISIBLE_DEVICES"] = "-1"
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    config._sn_results = []  # type: ignore[attr-defined]  # (tier, name, outcome, info)


@pytest.fixture(scope="session", autouse=True)
def _cpu_only() -> None:
    """Fail fast if TensorFlow can see a GPU although none was asked for."""
    if os.environ.get("SUPAERNOVA_TEST_GPU"):
        return
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        pytest.fail(
            f"TensorFlow sees {len(gpus)} GPU(s) but SUPAERNOVA_TEST_GPU is not set: the "
            "conftest must hide them (CUDA/HIP/ROCR_VISIBLE_DEVICES=-1) before importing "
            "supaernova, otherwise the goldens depend on the GPU vendor",
            pytrace=False,
        )


@pytest.fixture(scope="session")
def goldens_dir() -> Path:
    raise NotImplementedError("override the `goldens_dir` fixture in conftest.py")


@pytest.fixture(scope="session")
def golden_policy() -> dict[str, Any]:
    return {"require_verified": False}


def _dump(config: pytest.Config, stage: str, flat: dict[str, Any]) -> None:
    """Write `flat` to DIR/<tag>/<stage>.json (+ `_device.json`), for `device_equiv.py`.

    The tag must match what TensorFlow actually sees: a "gpu" dump that silently ran on the
    CPU (or a "cpu" one that ran on a GPU) would report a false equivalence.
    """
    import json
    import platform

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    tag = config.getoption("--device-tag") or (
        "gpu" if os.environ.get("SUPAERNOVA_TEST_GPU") else "cpu"
    )
    if (tag == "cpu") == bool(gpus):
        pytest.fail(
            f"device tag {tag!r} but TensorFlow sees {len(gpus)} GPU(s): use "
            "SUPAERNOVA_TEST_GPU=1 for a GPU run, and a non-cpu tag"
        )
    out = Path(config.getoption("--dump-fingerprints")) / tag
    golden.save_golden(out / f"{stage}.json", flat)
    details = [tf.config.experimental.get_device_details(g) for g in gpus]
    (out / "_device.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "tensorflow": tf.__version__,
                "gpus": [d.get("device_name", str(d)) for d in details],
                "machine": platform.node(),
                "platform": platform.platform(),
            },
            indent=1,
        )
        + "\n"
    )
    config._sn_results.append(
        ("fingerprint", stage, "dumped", {"keys": len(flat), "device": tag})
    )  # type: ignore[attr-defined]


@pytest.fixture
def check_golden(
    request: pytest.FixtureRequest,
    goldens_dir: Path,
    golden_policy: dict[str, Any],
) -> Callable[..., golden.Comparison | None]:
    config = request.config

    def check(stage: str, values: dict[str, Any]) -> golden.Comparison | None:
        flat = golden.flatten(values)
        if config.getoption("--dump-fingerprints"):
            _dump(config, stage, flat)
            return None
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
