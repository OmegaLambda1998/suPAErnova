import pytest

from supaernova.testing.fingerprints import posterior_fingerprint

pytestmark = pytest.mark.fingerprint

# Variant name -> golden name: real (test) SNe and the simulated SNe, then the same with
# photometry (real SNe with synthesised photometry; simulated spectra + photometry and
# photometry only), which take the posterior's photometric branch
VARIANTS = {
    "Posterior": "posterior",
    "SimPosterior": "sim_posterior",
    "PhotPosterior": "phot_posterior",
    "PhotSimPosterior": "phot_sim_posterior",
    "OnlyPhotSimPosterior": "only_phot_sim_posterior",
    "RealPhotPosterior": "real_phot_posterior",
    "PhotSampledSimPosterior": "phot_sampled_sim_posterior",
}


@pytest.mark.parametrize("name", VARIANTS)
def test_posterior_fingerprint(pipeline, check_golden, fingerprint, name):
    results = pipeline.run.posterior_step.results[name]
    step = pipeline.run.posterior_step.variants[name]
    check_golden(
        VARIANTS[name],
        fingerprint(
            ("posterior", name), lambda: posterior_fingerprint(step, results)
        ),
    )
