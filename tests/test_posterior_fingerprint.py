import pytest

from supaernova.testing.fingerprints import posterior_fingerprint

pytestmark = pytest.mark.fingerprint

# Variant name -> golden name: real (test) SNe, and the simulated SNe
VARIANTS = {"Posterior": "posterior", "SimPosterior": "sim_posterior"}


@pytest.mark.parametrize("name", VARIANTS)
def test_posterior_fingerprint(pipeline, check_golden, name):
    results = pipeline.run.posterior_step.results[name]
    step = pipeline.run.posterior_step.variants[name]
    check_golden(VARIANTS[name], posterior_fingerprint(step, results))
