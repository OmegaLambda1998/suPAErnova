# Copyright 2025 Patrick Armstrong
"""What the Sim and Posterior steps consume from a trained PAE and NFlow.

Besides the two models, those steps need a few statistics of the training data.
`LiveArtefacts` computes them from the PAE and NFlow step results; `FileArtefacts`
holds the values stored in a model file (see `supaernova.bundle.io`), which contains
no per-SN data.
"""

from typing import TYPE_CHECKING, Any

import numpy as np

from supaernova.configs.steps.bundle import BundleStepResult

if TYPE_CHECKING:
    from numpy import typing as npt

    from supaernova.configs.steps.data import DataStepResult
    from supaernova.configs.steps.nflow import NFlowStepResult
    from supaernova.configs.steps.pae import PAEStepResult

BOUNDS = tuple(
    f"{end}_{var}"
    for var in ("redshift", "phase", "wavelength")
    for end in ("min", "max")
)
SUBSETS = ("train", "test")


class Artefacts:
    """The PAE and NFlow models, their joint validity bounds and training statistics."""

    pae: Any
    nflow: Any
    min_redshift: float
    max_redshift: float
    min_phase: float
    max_phase: float
    min_wavelength: float
    max_wavelength: float

    def check_data(self, data: "DataStepResult") -> None:
        """Raise if `data` can't be used with these models."""

    def check_band_error(self, band_error: str) -> None:
        """Raise if this source can't provide the `band_error` model error."""

    def delta_m_support(self) -> float | None:
        """Largest |ΔM| the PAE encoder produced on the training SNe.

        ΔM is trained to stay near zero, so a posterior ΔM beyond this is the decoder
        being extrapolated (None without physical latents).
        """
        raise NotImplementedError

    def u_latent_bounds(self, subset: str) -> tuple[float, float]:
        """Bounds of the NFlow u-latents of a training `subset`, rounded out to 5."""
        raise NotImplementedError

    def recon_error(
        self, filters: "npt.NDArray[np.floating] | None"
    ) -> "tuple[Any, Any, Any, Any, Any]":
        """Model error of the PAE's round trip, per time bin.

        Returns:
            r and σ_ref of spectral pixels, r and σ_ref of the `filters` bands, and the
            time bin centres (see `TFPAEModel.recon_error`).
        """
        raise NotImplementedError

    def physical_latent_stats(self) -> "npt.NDArray[np.float64]":
        """(mean, std) of the encoded training ΔM and Δp, shape (2, 2)."""
        raise NotImplementedError


class LiveArtefacts(Artefacts):
    """Artefacts computed from the PAE and NFlow steps of this run."""

    def __init__(self, pae: "PAEStepResult", nflow: "NFlowStepResult") -> None:
        self.pae_result = pae
        self.nflow_result = nflow
        self.pae = pae.model
        self.nflow = nflow.model
        for bound in BOUNDS:
            fn = max if bound.startswith("min") else min
            setattr(self, bound, fn(getattr(nflow, bound), getattr(pae, bound)))

    def delta_m_support(self) -> float | None:
        if not self.pae.physical_latents:
            return None
        stage = self.pae.stage
        train_mask_sn = np.any(
            np.any(
                stage.train_mask
                & stage.train_wl_mask
                & stage.train_spec_mask
                & stage.train_sn_mask,
                axis=-1,
            ),
            axis=-1,
        )
        train_latents = self.pae_result.stages["train"][str(stage.stage)].latents
        return float(np.max(np.abs(train_latents[train_mask_sn, -2])))

    def u_latent_bounds(self, subset: str) -> tuple[float, float]:
        nearest = 5
        u_latents = self.nflow_result.models[subset].u_latents
        mask = getattr(self.nflow, f"{subset}_mask")[..., None]
        sn_mask = getattr(self.nflow, f"{subset}_sn_mask")
        spec_mask = getattr(self.nflow, f"{subset}_spec_mask")
        wl_mask = getattr(self.nflow, f"{subset}_wl_mask")
        mask_sn = np.any(np.any(mask & wl_mask & spec_mask & sn_mask, axis=-1), axis=-1)
        u_latents_min = np.min(u_latents[mask_sn], axis=0) / nearest
        u_latents_max = np.max(u_latents[mask_sn], axis=0) / nearest
        u_latents_min = (
            np.where(u_latents_min > 0, np.ceil(u_latents_min), np.floor(u_latents_min))
            * nearest
        )
        u_latents_max = (
            np.where(u_latents_max > 0, np.ceil(u_latents_max), np.floor(u_latents_max))
            * nearest
        )
        return np.min(u_latents_min), np.max(u_latents_max)

    def recon_error(
        self, filters: "npt.NDArray[np.floating] | None"
    ) -> "tuple[Any, Any, Any, Any, Any]":
        stage = self.pae.stage
        data = stage.data
        sigma = data.sigma
        errors = self.pae.recon_error(
            (
                data.phase,
                data.amplitude,
                sigma,
                stage.mask,
                stage.sn_mask,
                stage.spec_mask,
                stage.wl_mask,
                data.wavelength,
                sigma,
                data.throughput,
                data.effective_wavelength,
                data.spectra_mask,
                data.phot_mask,
            ),
            self.pae_result.min_phase,
            self.pae_result.max_phase,
            filters,
        )
        return errors[0], errors[1], errors[2], errors[3], errors[5]

    def physical_latent_stats(self) -> "npt.NDArray[np.float64]":
        # Encoded [ΔM, Δp] of the unmasked PAE training SNe
        encoded = np.asarray(self.nflow.train_cov_latents)[
            np.asarray(self.nflow.train_mask)[:, 0]
        ]
        return np.array(
            [
                [float(np.mean(encoded[:, i])), float(np.std(encoded[:, i]))]
                for i in range(2)
            ]
        )


def resolve_artefacts(pae: Any, nflow: Any) -> Artefacts:
    """The artefacts of a Sim or Posterior step's `pae` and `nflow` results."""
    bundled = [isinstance(result, BundleStepResult) for result in (pae, nflow)]
    if not any(bundled):
        return LiveArtefacts(pae, nflow)
    if not all(bundled) or pae.bundle_name != nflow.bundle_name:
        msg = "`pae` and `nflow` must both name the same bundle, or neither"
        raise ValueError(msg)
    return pae.artefacts


class FileArtefacts(Artefacts):
    """Artefacts restored from a model file."""

    def __init__(
        self,
        *,
        pae: Any,
        nflow: Any,
        meta: dict[str, Any],
        stats: "dict[str, npt.NDArray[Any]]",
    ) -> None:
        self.pae = pae
        self.nflow = nflow
        self.meta = meta
        self.stats = stats
        for bound in BOUNDS:
            setattr(self, bound, meta["bounds"][bound])

    def check_data(self, data: "DataStepResult") -> None:
        # Times are phases rescaled by the data step's phase range, so it must be the
        # one the models were trained with
        for bound in ("min_phase", "max_phase"):
            trained, given = self.meta["data"][bound], getattr(data, bound)
            if given != trained:
                msg = (
                    f"The model file was trained with data `{bound} = {trained}`, "
                    f"but the data step has `{bound} = {given}`"
                )
                raise ValueError(msg)
        trained_wl = self.stats["wavelength"]
        given_wl = np.asarray(data.data.wavelength[0, 0])
        if given_wl.shape != trained_wl.shape or not np.allclose(
            given_wl, trained_wl, rtol=1e-6, atol=0
        ):
            msg = (
                f"The data's wavelength grid ({len(given_wl)} points, "
                f"{given_wl[0]:.2f}-{given_wl[-1]:.2f}) differs from the model file's "
                f"({len(trained_wl)} points, {trained_wl[0]:.2f}-{trained_wl[-1]:.2f})"
            )
            raise ValueError(msg)

    def check_band_error(self, band_error: str) -> None:
        if band_error != "propagated":
            msg = (
                f'`band_error = "{band_error}"` needs the training spectra, which a '
                'model file does not hold: use `band_error = "propagated"`'
            )
            raise ValueError(msg)

    def delta_m_support(self) -> float | None:
        return self.meta["delta_m_support"]

    def u_latent_bounds(self, subset: str) -> tuple[float, float]:
        lower, upper = self.stats[f"u_latent_bounds_{subset}"]
        return lower, upper

    def recon_error(
        self, filters: "npt.NDArray[np.floating] | None"
    ) -> "tuple[Any, Any, Any, Any, Any]":
        r = self.stats["recon_error"]
        # No band-level errors are stored: NaN makes any use of them obvious
        n_bands = 0 if filters is None else len(filters)
        band = np.full((n_bands, r.shape[-1]), np.nan, dtype=r.dtype)
        return (
            r,
            self.stats["sigma_ref"],
            band,
            band,
            self.stats["recon_error_centers"],
        )

    def physical_latent_stats(self) -> "npt.NDArray[np.float64]":
        return self.stats["physical_latent_stats"]
