import pytest

from supaernova.testing.fingerprints import config_fingerprint, data_fingerprint

pytestmark = pytest.mark.fingerprint


def test_data_fingerprint(data_only, check_golden):
    step = data_only.run.data_step.variants["Data"]
    npz = data_only.out / "results" / "DataStep" / "Data" / "data.npz"
    assert npz.exists()
    check_golden(
        "data",
        {"config": config_fingerprint(step.options), "data": data_fingerprint(npz)},
    )
