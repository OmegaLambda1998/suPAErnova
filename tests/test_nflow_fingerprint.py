import pytest

from supaernova.testing.fingerprints import nflow_fingerprint

pytestmark = pytest.mark.fingerprint


def test_nflow_fingerprint(pipeline, check_golden, fingerprint):
    results = pipeline.run.nflow_step.results["NFlow"]  # sets up the data, PAE and flow
    step = pipeline.run.nflow_step.variants["NFlow"]
    check_golden(
        "nflow", fingerprint("nflow", lambda: nflow_fingerprint(step, results))
    )
