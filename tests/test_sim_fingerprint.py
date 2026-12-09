import pytest

from supaernova.testing.fingerprints import sim_fingerprint

pytestmark = pytest.mark.fingerprint

# Variant name -> golden name: spectra only, spectra + photometry, photometry only
VARIANTS = {
    "SimData": "sim",
    "PhotSim": "phot_sim",
    "OnlyPhotSim": "only_phot_sim",
    "PhotSampledSim": "phot_sampled_sim",  # true dM, dp drawn from the PAE prior
}


@pytest.mark.parametrize("name", VARIANTS)
def test_sim_fingerprint(pipeline, check_golden, name):
    step = pipeline.run.sim_step.variants[name]
    results_dir = pipeline.out / "results" / "SimStep" / name
    assert (results_dir / "truth.npz").exists()
    fp = sim_fingerprint(step, results_dir)
    assert ("phot" in fp["data"]) == (name != "SimData")
    check_golden(VARIANTS[name], fp)
