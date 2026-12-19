"""`photometry_sigma`, as `band_error = "propagated"` uses it: a band's model error is the
spectral model error integrated through its filter.

The reference is written out independently of the code under test, with plain numpy loops:
for a band row the model σ at its effective-wavelength bin is
``sqrt(sum_i k_i**2 (r_i sqrt(A_i**2 + σref_i**2))**2)``, k the filter's normalised trapezoid
kernel; a spectral row keeps the per-pixel ``r sqrt(A**2 + σref**2)``.
"""

from __future__ import annotations

import numpy as np

from supaernova._tf import tf
from supaernova.steps.pae.tf.photometry import band_kernel, photometry_sigma


def _kernel(wl: np.ndarray, tp: np.ndarray) -> np.ndarray:
    """Normalised weights of the band integral ``sum(k * A)`` (trapezoid, photon weighted)."""
    w = np.zeros_like(wl)
    d = np.diff(wl)
    w[:-1] += d / 2
    w[1:] += d / 2
    k = w * tp * wl
    return k / k.sum()


def test_propagated_band_error_matches_numpy_reference() -> None:
    rng = np.random.default_rng(0)
    n_sn, n_spec, n_wl, n_walk = 3, 4, 60, 2
    wl = np.linspace(3300.0, 8600.0, n_wl)
    centres = [4400.0, 5500.0, 6500.0]
    tp = np.stack(
        [np.exp(-0.5 * ((wl - c) / 400.0) ** 2) for c in centres], axis=-1
    )  # (n_wl, 3)
    n_f = len(centres)

    wavelength = np.broadcast_to(wl, (n_sn, n_spec, n_wl)).astype(np.float32)
    throughput = np.zeros((n_sn, n_spec, n_wl, n_f), np.float32)
    effective = np.zeros_like(throughput)
    spectra = np.zeros((n_sn, n_spec, 1), np.float32)
    phot = np.zeros_like(spectra)
    # Rows 0, 1: spectra. Rows 2, 3: one band each (filters 0 and 2) at its peak bin.
    spectra[:, :2] = 1
    phot[:, 2:] = 1
    for s, f in ((2, 0), (3, 2)):
        throughput[:, s, :, f] = tp[:, f]
        effective[:, s, np.argmax(tp[:, f]), f] = 1

    pixel_sd = rng.uniform(0.02, 0.1, (n_walk, n_sn, n_spec, n_wl)).astype(np.float32)
    out = photometry_sigma(
        tf.constant(pixel_sd),
        band_kernel(wavelength, throughput),
        effective,
        spectra,
        phot,
    ).numpy()

    expected = np.zeros_like(out)
    expected[:, :, :2] = pixel_sd[:, :, :2]
    for s, f in ((2, 0), (3, 2)):
        k = _kernel(wl, tp[:, f])
        band = np.sqrt(np.sum((k * pixel_sd[:, :, s]) ** 2, axis=-1))  # (walk, sn)
        expected[:, :, s, np.argmax(tp[:, f])] = band
    np.testing.assert_allclose(out, expected, rtol=2e-5, atol=1e-9)

    # A spectral row is returned as is, bit for bit.
    np.testing.assert_array_equal(out[:, :, :2], pixel_sd[:, :, :2])

    # A band is a weighted mean, so its error is below the typical pixel error.
    assert (out[:, :, 2].max(axis=-1) < pixel_sd[:, :, 2].mean(axis=-1)).all()
