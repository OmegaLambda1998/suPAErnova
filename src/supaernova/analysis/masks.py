"""SN selection shared by the dispersion plot and the analysis notebooks.

`DispersionPlotter.plot_dispersion` is the baseline: its "combined" mask is the
sample every headline RMS/NMAD is quoted on. Everything that wants the same sample
(notebooks in `suPAErnova_redux/notebooks`, the `select` option of the posterior plots,
ad-hoc scripts) calls `sn_masks` instead of re-deriving it, so a change to the
selection reaches the plots and the notebooks together.

Each cut is its own function (`finite_mask`, `delta_m_support_mask`, `u_latents_mask`,
`outlier_mask`,
`peak_phase_mask`, `r_hat_mask`, `boone_masks`), switched on or off in `MaskOptions`.
Edit `DEFAULT_OPTIONS` to change the selection everywhere.

All arrays are in **redshift order** (`SNMasks.order` maps back to the model's
order), matching the dispersion plot. The per-cut functions take the posterior samples
(`PosteriorStepResult.hmc`) in model order and a `central` index (see
`max_central_index`), and return model-order masks except where noted.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import chi2, norm

if TYPE_CHECKING:
    import pandas as pd
    from numpy import typing as npt


@dataclass
class MaskOptions:
    """Which cuts feed the SNPAE mask (`SNMasks.snpae`). The defaults are the headline selection."""

    # Max-central |ΔM| within the largest |ΔM| the encoder produced on its training SNe
    # (`model.delta_m_support`). Skipped if the model has none.
    delta_m_support: bool = False
    # Max-central (ΔAv, u1, u2, u3) inside `model.u_latent_bounds`
    u_latents: bool = False
    # Drop SNe unusual in both their latents and ΔM (`outlier_mask`). `outlier_alpha`
    # sets both thresholds. This cuts on ΔM, so it lowers the ΔM scatter partly by
    # construction: quote results with and without it
    outlier: bool = True
    outlier_alpha: float = 0.05
    # Peak phase (observed phase + max-central Δp·range) within `peak_phase_max` days of 0
    peak_phase: bool = False
    peak_phase_max: float = 5.0
    # Max per-parameter R-hat NMAD below the Tukey fence
    r_hat: bool = False


# Edit this (or pass your own) to change the selection everywhere
DEFAULT_OPTIONS = MaskOptions()


@dataclass
class SNMasks:
    order: "npt.NDArray[np.intp]"  # redshift sort: model order -> sorted order
    names: "npt.NDArray[Any]"
    redshift: "npt.NDArray[np.floating]"
    # SN has at least one usable (selected, unmasked) spectrum or photometry point
    sn: "npt.NDArray[np.bool_]"
    # Finite max-central ΔM, plus whichever `MaskOptions` cuts are enabled
    snpae: "npt.NDArray[np.bool_]"
    twins: "npt.NDArray[np.bool_]"  # Boone+21 `mask_twins`
    salt: "npt.NDArray[np.bool_]"  # Boone+21 `mask_salt`
    # `sn & snpae & twins & salt`, falling back to `sn & snpae` if that is empty
    combined: "npt.NDArray[np.bool_]"
    # Names dropped by the ΔM support cut (finite ΔM only); empty if it is disabled
    delta_m_flagged: "npt.NDArray[Any]"

    def select(self, mask: bool = True) -> "npt.NDArray[np.bool_]":
        """`combined` if `mask`, else just the SNe with data."""
        return self.combined if mask else self.sn


def max_central_index(log_prob: "npt.NDArray[Any]") -> "npt.NDArray[np.intp]":
    """Per-SN sample index closest to that SN's highest log-prob (`axis=0` = samples)."""
    return np.argmin(np.abs(log_prob - np.max(log_prob, axis=0)[None, ...]), axis=0)


def _at_central(
    values: "npt.NDArray[Any]", central: "npt.NDArray[np.intp]"
) -> "npt.NDArray[Any]":
    """`values[sample, sn, ...]` at each SN's max-central sample."""
    return values[central, np.arange(central.shape[0])]


def data_mask(
    input_mask: "npt.NDArray[np.bool_]",
) -> "npt.NDArray[np.bool_]":
    """SNe with at least one unmasked spectrum / photometry point (model order)."""
    return np.any(np.any(input_mask, axis=-1), axis=-1)


def finite_mask(hmc: Any, central: "npt.NDArray[np.intp]") -> "npt.NDArray[np.bool_]":
    """Max-central ΔM is finite (model order)."""
    return np.isfinite(_at_central(hmc.delta_m, central))


def delta_m_support_mask(
    model: Any, hmc: Any, central: "npt.NDArray[np.intp]"
) -> "npt.NDArray[np.bool_]":
    """Max-central |ΔM| is within `model.delta_m_support` (model order).

    Outside it the posterior has routed brightness into the (unconstrained) grey ΔM
    rather than ΔAv/z, leaving the range the decoder was trained on. All-True if the
    model has no support. NaN ΔM passes here; `finite_mask` catches it.
    """
    support = getattr(model, "delta_m_support", None)
    keep = np.ones(central.shape[0], dtype=bool)
    if support is None:
        return keep
    with np.errstate(invalid="ignore"):
        return ~(np.abs(_at_central(hmc.delta_m, central)) > support)


def u_latents_mask(
    model: Any, hmc: Any, central: "npt.NDArray[np.intp]"
) -> "npt.NDArray[np.bool_]":
    """Max-central (ΔAv, u1, u2, u3) all inside `model.u_latent_bounds` (model order)."""
    # Columns 2:6 of the samples are (u_delta_av, u1, u2, u3)
    max_us = _at_central(hmc.samples, central)[:, 2:6]
    bounds = model.u_latent_bounds
    return np.all((max_us > bounds[0]) & (max_us < bounds[-1]), axis=-1)


def outlier_mask(
    model: Any,
    hmc: Any,
    central: "npt.NDArray[np.intp]",
    reference: "npt.NDArray[np.bool_]",
    alpha: float = 0.05,
) -> "npt.NDArray[np.bool_]":
    """Drop SNe that are unusual in both their u latents and their ΔM (model order).

    An SN is cut only if, at its max-central sample, both
      |u|² > the χ²_k quantile (k u latents, ΔAv included if the NFlow models it), and
      |ΔM - median| / NMAD > the two-sided normal quantile,
    each with false-positive rate √`alpha`, so that an ordinary SN is cut with
    probability `alpha` if the two are independent. The u latents are standard normal
    under their prior; ΔM has none, so it is scaled by the `reference` SNe.
    """
    # Column 2 is u_delta_av, unused (not a latent) without NFlow physical latents
    start = 2 if model.nflow.physical_latents else 3
    u = _at_central(hmc.samples, central)[:, start:]
    delta_m = _at_central(hmc.delta_m, central)
    ref = delta_m[reference & np.isfinite(delta_m)]
    median = np.median(ref)
    nmad = 1.4826 * np.median(np.abs(ref - median))
    tail = np.sqrt(alpha)
    odd_latents = np.sum(u**2, axis=-1) > chi2.isf(tail, u.shape[-1])
    odd_delta_m = np.abs(delta_m - median) > norm.isf(tail / 2) * nmad
    return ~(odd_latents & odd_delta_m)


def peak_phase_mask(
    model: Any,
    hmc: Any,
    central: "npt.NDArray[np.intp]",
    max_phase: float = 5.0,
) -> "npt.NDArray[np.bool_]":
    """Fitted phase of the closest-to-peak row is within `max_phase` of 0 (model order)."""
    max_delta_p = _at_central(hmc.delta_p, central)
    phase = (
        model.data.phase
        + (max_delta_p * (model.max_phase - model.min_phase))[:, None, None]
    )
    peak_phase = phase[
        np.arange(model.data.mask.shape[0]),
        np.argmin(np.abs(phase)[..., 0], axis=-1),
        0,
    ]
    return np.abs(peak_phase) < max_phase


def r_hat_mask(
    model: Any,
    hmc: Any,
    reference: "npt.NDArray[np.bool_]",
) -> "npt.NDArray[np.bool_]":
    """Max per-parameter R-hat NMAD is below the Tukey fence (model order).

    The quartiles are taken over the `reference` SNe (the rest of the SNPAE mask).
    """
    unmasked = hmc.r_hat
    finite = np.isfinite(unmasked) & model.sn_mask[..., 0, 0][:, None]
    r_hat = np.where(finite, unmasked, np.zeros_like(unmasked))
    median = np.median(r_hat.ravel())
    mad = np.median(np.abs(r_hat.ravel() - median))
    r_hat = np.max(0.6745 * (r_hat - median) / mad, axis=-1)
    q1, q3 = np.quantile(r_hat[reference], [0.25, 0.75])
    return r_hat < q3 + 1.5 * (q3 - q1)


def boone_masks(
    names: "npt.NDArray[Any]", twins: "pd.DataFrame | None"
) -> "tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]":
    """Boone+21 `(mask_twins, mask_salt)` per name; SNe not in the table are False.

    Both all-True if there is no table.
    """
    if twins is None:
        return np.ones(names.shape, dtype=bool), np.ones(names.shape, dtype=bool)
    table = twins.drop_duplicates("snf_name").set_index("snf_name")
    in_table = np.isin(names, table.index)
    out = []
    for column in ("mask_twins", "mask_salt"):
        keep = np.zeros(names.shape, dtype=bool)
        keep[in_table] = table.loc[names[in_table], column].to_numpy(dtype=bool)
        out.append(keep)
    return out[0], out[1]


def compute_sn_masks(
    model: Any,
    hmc: Any,
    *,
    input_mask: "npt.NDArray[np.bool_]",
    order: "npt.NDArray[np.intp]",
    names: "npt.NDArray[Any]",
    redshift: "npt.NDArray[np.floating]",
    amplitude_finite: "npt.NDArray[np.bool_] | None" = None,
    twins: "pd.DataFrame | None" = None,
    options: MaskOptions | None = None,
) -> SNMasks:
    """Combine the cuts selected by `options`.

    `input_mask` is the (N_SN, N_spec, N_wl) validity mask in *model* order; `names`
    and `redshift` are already in redshift order; `hmc` is `PosteriorStepResult.hmc`.
    `amplitude_finite` (redshift order) overrides `finite_mask`: the dispersion plot
    passes its weighted-amplitude finiteness.
    """
    options = DEFAULT_OPTIONS if options is None else options
    central = max_central_index(hmc.log_prob)

    sn = data_mask(input_mask)[order]

    # === SNPAE mask ===
    if amplitude_finite is None:
        snpae = finite_mask(hmc, central)[order]
    else:
        snpae = np.asarray(amplitude_finite, dtype=bool).copy()

    delta_m_flagged = names[:0]
    if options.delta_m_support:
        support = delta_m_support_mask(model, hmc, central)[order]
        delta_m_flagged = names[~support & finite_mask(hmc, central)[order]]
        snpae &= support
    if options.u_latents:
        snpae &= u_latents_mask(model, hmc, central)[order]
    if options.peak_phase:
        snpae &= peak_phase_mask(model, hmc, central, options.peak_phase_max)[order]
    if options.r_hat:
        snpae &= r_hat_mask(model, hmc, snpae[np.argsort(order)])[order]

    # === Boone+21 (Twins / SALT) masks ===
    twins_mask, salt_mask = boone_masks(names, twins)

    # Last, as ΔM is scaled by the SNe that pass everything else
    if options.outlier:
        reference = sn & snpae & twins_mask & salt_mask
        if not np.any(reference):
            reference = sn & snpae
        snpae &= outlier_mask(
            model, hmc, central, reference[np.argsort(order)], options.outlier_alpha
        )[order]

    combined = sn & snpae & twins_mask & salt_mask
    if np.count_nonzero(combined) == 0:
        combined = sn & snpae

    return SNMasks(
        order=order,
        names=names,
        redshift=redshift,
        sn=sn,
        snpae=snpae,
        twins=twins_mask,
        salt=salt_mask,
        combined=combined,
        delta_m_flagged=delta_m_flagged,
    )


def sn_masks(
    model: Any,
    results: Any,
    twins: "pd.DataFrame | None" = None,
    *,
    input_mask: "npt.NDArray[np.bool_] | None" = None,
    options: MaskOptions | None = None,
) -> SNMasks:
    """Masks for one posterior `model` / `results` pair (notebook entry point).

    `twins` is the Boone+21 table (`twins/boone21_sn.csv`, as the dispersion plot's
    `twins` option). `input_mask` defaults to the model's own validity masks, i.e.
    what the dispersion plot sees without an analysis `filter`.
    """
    order = np.argsort(model.data.redshift[:, 0, 0])
    if input_mask is None:
        input_mask = (
            model.data_mask
            & model.sn_mask
            & model.spec_mask
            & model.wl_mask
            & (model.data_spectra_mask | model.data_phot_mask)
        )
    return compute_sn_masks(
        model,
        results.hmc,
        input_mask=input_mask,
        order=order,
        names=results.sn_name[..., 0, 0][order],
        redshift=model.data.redshift[:, 0, 0][order],
        twins=twins,
        options=options,
    )
