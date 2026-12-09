import pytest
import synthetic

from supaernova.testing.fingerprints import config_fingerprint, data_fingerprint

pytestmark = pytest.mark.fingerprint

# Variant name -> golden name: spectra only, then synthesised photometry (alternating
# spectra and photometry epochs, photometry only)
VARIANTS = {
    "Data": "data",
    "PhotData": "phot_data",
    "OnlyPhotData": "only_phot_data",
    "RealPhotData": "real_phot_data",  # real photometric rows (`filt` in the meta file)
}


@pytest.mark.parametrize("name", VARIANTS)
def test_data_fingerprint(data_only, check_golden, name):
    step = data_only.run.data_step.variants[name]
    npz = data_only.out / "results" / "DataStep" / name / "data.npz"
    assert npz.exists()
    fp = data_fingerprint(npz)
    assert ("phot" in fp) == (name != "Data")
    if name == "RealPhotData":
        # Every photometric row written must survive: a band whose filter reaches the edge of
        # the wavelength grid is silently dropped by the data step
        assert fp["phot"]["n_phot_rows"] == synthetic.REAL_PHOT_ROWS
    check_golden(
        VARIANTS[name], {"config": config_fingerprint(step.options), "data": fp}
    )
