"""Fingerprints of forward-only quantities must be identical when computed twice.

Guards against hidden nondeterminism (thread-count-dependent reductions, `NPROC`-dependent
walker counts, unseeded draws), which would make every golden comparison flaky. The
trained checkpoints are loaded, not retrained, so this isolates the evaluation paths.
Across processes the same holds: rerunning the suite against the goldens is the check.
"""

import numpy as np
import pytest

from supaernova.testing import golden
from supaernova.testing.fingerprints import (
    nflow_fingerprint,
    pae_fingerprint,
    posterior_fingerprint,
)

pytestmark = pytest.mark.fingerprint


def _same(a, b):
    """`a` may be the memoised value the golden test also uses; `b` is always a fresh run."""
    comp = golden.compare("determinism", golden.flatten(a), golden.flatten(b))
    assert comp.ok, comp.report()


def test_pae_evaluation_is_deterministic(pipeline, fingerprint):
    pipeline.run.pae_step.results["PAE"]
    step = pipeline.run.pae_step.variants["PAE"]
    run = lambda: pae_fingerprint(step)  # noqa: E731
    _same(fingerprint("pae", run), run())


def test_nflow_evaluation_is_deterministic(pipeline, fingerprint):
    results = pipeline.run.nflow_step.results["NFlow"]
    step = pipeline.run.nflow_step.variants["NFlow"]
    run = lambda: nflow_fingerprint(step, results)  # noqa: E731
    _same(fingerprint("nflow", run), run())


@pytest.mark.parametrize("name", ["PhotPosterior", "OnlyPhotSimPosterior"])
def test_photometric_posterior_evaluation_is_deterministic(pipeline, fingerprint, name):
    """The photometric likelihood (and its no-spectra fallback) at fixed positions."""
    results = pipeline.run.posterior_step.results[name]
    step = pipeline.run.posterior_step.variants[name]
    run = lambda: posterior_fingerprint(step, results)  # noqa: E731
    _same(fingerprint(("posterior", name), run), run())


def test_goldens_have_no_nan_only_targets(goldens_dir):
    """A golden whose key values are all non-finite cannot detect anything."""
    import json

    for path in sorted(goldens_dir.glob("*.json")):
        values = json.loads(path.read_text())
        loss_like = {k: v for k, v in values.items() if "loss" in k or "log_prob" in k}
        if loss_like:
            finite = [v for v in loss_like.values() if isinstance(v, (int, float))]
            assert finite, f"{path.name}: no finite loss/log_prob values"
            assert not np.all(np.isnan(finite))
