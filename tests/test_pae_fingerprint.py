import pytest

from supaernova.testing.fingerprints import pae_fingerprint

pytestmark = pytest.mark.fingerprint


def test_pae_fingerprint(pipeline, check_golden, fingerprint):
    pipeline.run.pae_step.results["PAE"]  # gather results: sets up data, masks, stages
    step = pipeline.run.pae_step.variants["PAE"]
    check_golden("pae", fingerprint("pae", lambda: pae_fingerprint(step)))
