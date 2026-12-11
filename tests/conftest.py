from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent))

# CPU forcing has to happen here, before anything imports TensorFlow: `supaernova._tf`
# enumerates the GPUs when the package is imported (which loading the plugin below does), so
# the plugin's own `pytest_configure` is too late. Without it the tests run on a GPU if there
# is one, and the goldens would be tied to that vendor. SUPAERNOVA_TEST_GPU=1 opts out.
if not os.environ.get("SUPAERNOVA_TEST_GPU"):
    for _var in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        os.environ[_var] = "-1"

pytest_plugins = ["supaernova.testing.plugin"]

import synthetic


def _opts(stage: str) -> dict[str, Any]:
    """Options injected into a stage from ``SUPAERNOVA_TEST_OPTS``.

    ``SUPAERNOVA_TEST_OPTS='{"pae": {"mask_fraction": 0.5}}'`` runs the suite with
    that change, to check that a fingerprint notices it (sensitivity experiments only).
    """
    return json.loads(os.environ.get("SUPAERNOVA_TEST_OPTS", "{}")).get(stage, {})


def _sigma_scale() -> float:
    return float(os.environ.get("SUPAERNOVA_TEST_SIGMA_SCALE", "1"))


@pytest.fixture(scope="session")
def goldens_dir() -> Path:
    # SUPAERNOVA_GOLDENS_DIR writes/reads a candidate set elsewhere (as in suPAErnova_redux/tests)
    return Path(
        os.environ.get("SUPAERNOVA_GOLDENS_DIR", Path(__file__).parent / "goldens")
    )


@dataclass
class Pipeline:
    run: Any  # RunConfig after `run.run()`
    root: Path  # raw inputs
    out: Path  # step outputs


def _run(root: Path, steps: dict[str, Any], *, cache: Any = None) -> Pipeline:
    from supaernova.supaernova import prepare_config
    from supaernova.testing.plugin import run_pipeline

    out = root / "out"
    # force: fresh runs recompute everything; a cache hit loads what is there
    hit = cache is not None and cache.hit
    run = prepare_config(steps, base_path=root, out_path=out, force=not hit)
    run_pipeline(run, cache)
    return Pipeline(run=run, root=root, out=out)


@pytest.fixture(scope="session")
def data_only(tmp_path_factory: pytest.TempPathFactory) -> Pipeline:
    """The data step alone (about 1 s)."""
    root = tmp_path_factory.mktemp("synthetic_data")
    synthetic.write_raw_inputs(root, sigma_scale=_sigma_scale())
    return _run(root, synthetic.data_config(root, **_opts("data")))


@pytest.fixture(scope="session")
def pipeline(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> Pipeline:
    """Data -> PAE -> NFlow -> Sim -> Posterior on the synthetic raw inputs, run once.

    With ``--pipeline-cache`` the outputs persist between sessions (see ``PipelineCache``).
    """
    from supaernova.testing.plugin import pipeline_cache

    cache = pipeline_cache(
        request.config,
        "synthetic",
        files=[Path(__file__).parent / "synthetic.py"],
        text=json.dumps([os.environ.get("SUPAERNOVA_TEST_OPTS", ""), _sigma_scale()]),
    )
    root = cache.path if cache else tmp_path_factory.mktemp("synthetic")
    synthetic.write_raw_inputs(root, sigma_scale=_sigma_scale())
    result = _run(
        root,
        {
            **synthetic.data_config(root, **_opts("data")),
            **synthetic.pae_config(**_opts("pae")),
            **synthetic.nflow_config(**_opts("nflow")),
            **synthetic.sim_config(**_opts("sim")),
            **synthetic.posterior_config(**_opts("posterior")),
        },
        cache=cache,
    )
    return result
