import pytest

from supaernova.testing.fingerprints import sim_fingerprint

pytestmark = pytest.mark.fingerprint


def test_sim_fingerprint(pipeline, check_golden):
    step = pipeline.run.sim_step.variants["SimData"]
    results_dir = pipeline.out / "results" / "SimStep" / "SimData"
    assert (results_dir / "truth.npz").exists()
    check_golden("sim", sim_fingerprint(step, results_dir))
