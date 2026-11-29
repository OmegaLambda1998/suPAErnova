from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt


class Filter:
    def __init__(self, path: Path):
        self.name = path.stem
        lines = path.read_text(encoding="utf8").strip().split("\n")
        self.zp = float(lines[0])
        self.wavelength = np.array(
            [float(line.strip().split()[0]) for line in lines[1:]]
        )
        self.throughput = np.array(
            [float(line.strip().split()[1]) for line in lines[1:]]
        )
        self.effective_wavelength = self.wavelength[np.argmax(self.throughput)]


def valid_bands(
    throughput: "npt.NDArray[np.floating]",
    pixel_valid: "npt.NDArray[np.bool_]",
) -> "npt.NDArray[np.bool_]":
    """Which filters of each row can be integrated without touching an invalid pixel.

    A band is valid only if every pixel its filter covers is valid, since the data's
    band was integrated over the whole filter and a model band that skips a pixel
    would be truncated, hence biased.

    Args:
        throughput: ``(..., n_wl, n_filters)``. The last slot is the spectrum slot (zero
            throughput) and is always invalid.
        pixel_valid: ``(..., n_wl)``. Whether each pixel holds a finite flux with a
            positive σ inside the row's valid wavelength range.

    Returns:
        ``(..., n_filters - 1)`` bool, one per real filter.
    """
    covered = throughput[..., :-1] > 0
    touches_invalid = np.any(covered & ~pixel_valid[..., None], axis=-2)
    return np.any(covered, axis=-2) & ~touches_invalid


def band_validity(
    throughput: "npt.NDArray[np.floating]",
    effective_wavelength: "npt.NDArray[np.floating]",
    pixel_valid: "npt.NDArray[np.bool_]",
    band_pixel_valid: "npt.NDArray[np.bool_]",
    phot_mask: "npt.NDArray[np.bool_]",
    support: "npt.NDArray[np.floating] | None",
    wavelength: "npt.NDArray[np.floating]",
) -> "npt.NDArray[np.bool_]":
    """Which bands of each row can be kept in the likelihood.

    A band is kept if it has an effective-wavelength bin, every pixel under it is valid
    (`band_pixel_valid`), the pixel at its effective wavelength holds a datum
    (`pixel_valid`), the row is photometry
    (`phot_mask`), and, if `support` is given, its filter lies inside the wavelength
    grid.

    Args:
        throughput: ``(..., n_wl, n_filters)``, last slot the spectrum slot.
        effective_wavelength: ``(..., n_wl, n_filters)``, one-hot at each filter's bin.
        pixel_valid: ``(..., n_wl)``. Pixels holding a finite flux with σ > 0.
        band_pixel_valid: ``(..., n_wl)``. Pixels a band may integrate over.
        phot_mask: ``(..., 1)``. Whether the row carries photometry.
        support: ``(n_filters - 1, 2)``. Each filter's wavelength range where its
            throughput is positive, in the same frame as `wavelength`. Only for real
            photometry, whose band was integrated over the whole filter. Synthetic
            bands are integrated over the grid, which truncates data and model alike,
            so pass None.
        wavelength: ``(..., n_wl)``. The wavelength grid.

    Returns:
        ``(..., n_filters - 1)`` bool, one per real filter.
    """
    band_ok = valid_bands(throughput, band_pixel_valid)
    if support is not None:
        band_ok &= (wavelength[..., :1] <= support[:, 0]) & (
            wavelength[..., -1:] >= support[:, 1]
        )
    # The band needs an effective-wavelength bin, and that bin must itself hold a datum
    has_bin = effective_wavelength[..., :-1] > 0
    band_ok &= np.any(has_bin, axis=-2)
    band_ok &= ~np.any(has_bin & ~pixel_valid[..., None], axis=-2)
    return band_ok & phot_mask.astype(bool)


def likelihood_mask(
    spectrum_row: "npt.NDArray[np.bool_]",
    pixel_valid: "npt.NDArray[np.bool_]",
    effective_wavelength: "npt.NDArray[np.floating]",
) -> "npt.NDArray[np.bool_]":
    """The bins holding a datum: a spectrum's valid pixels, and each kept band's
    effective-wavelength bin.

    Args:
        spectrum_row: ``(...,)``. Rows that are spectra.
        pixel_valid: ``(..., n_wl)``.
        effective_wavelength: ``(..., n_wl, n_filters)``, already zeroed for dropped
            bands, last slot the spectrum slot.
    """
    return (spectrum_row[..., None] & pixel_valid) | np.any(
        effective_wavelength[..., :-1] > 0, axis=-1
    )
