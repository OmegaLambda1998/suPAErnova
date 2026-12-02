import copy
from typing import TYPE_CHECKING, Any, Literal
from pathlib import Path

import numpy as np

from supaernova.utils import (
    pp,
    max_central,
    jackknife_resample,
    bootstrap_resample,
    SNR,
)

from .spectra import SpectraPlot, SpectraPlotter
from .analysis import Plotter, scale_lightness

if TYPE_CHECKING:
    from numpy import typing as npt
    import pandas as pd

    from supaernova.configs.steps.data import LazySNPAEData
    from supaernova.configs.steps.posterior import PosteriorStepResult
    from supaernova.steps.posterior import PosteriorModel

    from .analysis import Axis, Figure


class DispersionPlot(SpectraPlot):
    subset: Literal["train", "test", "all"]
    legacy: tuple[Path, ...] | None = None
    # Twins catalogue (e.g. twins/boone21_sn.csv) relative to the data dir; needs
    # snf_name, mask_twins, mask_salt, hr_rbtl_twins, hr_rbtl_err, hr_pec_vel_err
    twins: str | None = None
    reduce: Literal["mean", "median", "max_central"] = "max_central"
    # Part of the "SNPAE Mask" (so also in "All Masks"). Branch+06 shallow-silicon
    # SNe (incl. 91T-like), measured from the
    # data spectra themselves. "exclude" masks only the SNe flagged shallow silicon
    # (emulating a PAE trained without them): everything else is kept, including
    # SNe with no usable spectrum near max light that cannot be classified.
    # "only" keeps just the flagged SNe, so unclassifiable SNe are dropped.
    shallow_si: Literal["exclude", "only"] | None = None
    # Use the spectrum closest to max light, within this many rest-frame days
    shallow_si_max_phase: float = 5.0
    # Branch+06 cuts on the pseudo-equivalent widths [A]
    shallow_si_max_ew_5972: float = 30.0
    shallow_si_max_ew_6355: float = 70.0


# Rest-frame (blue, red) windows [A] in which the pseudo-continuum edge of each
# Si II feature is taken as the highest-flux pixel (Folatelli+13-style).
_SI5972_EDGES = ((5500.0, 5700.0), (5850.0, 6000.0))
_SI6355_EDGES = ((5900.0, 6100.0), (6200.0, 6600.0))


def _pseudo_ew(
    wl: "npt.NDArray[Any]",
    flux: "npt.NDArray[Any]",
    valid: "npt.NDArray[Any]",
    edges: "tuple[tuple[float, float], tuple[float, float]]",
    min_coverage: float = 0.9,
) -> float:
    """Pseudo-equivalent width [A] of one absorption feature, or NaN if the
    spectrum doesn't cover it. The continuum is the straight line through the
    brightest pixel in each edge window."""
    pts = []
    for lo, hi in edges:
        w = (wl >= lo) & (wl <= hi)
        if w.sum() < 2 or valid[w].mean() < min_coverage:
            return np.nan
        w &= valid
        i = np.argmax(np.where(w, flux, -np.inf))
        pts.append((wl[i], flux[i]))
    (x0, f0), (x1, f1) = pts
    if x1 <= x0 or f0 <= 0 or f1 <= 0:
        return np.nan
    inside = (wl >= x0) & (wl <= x1)
    if inside.sum() < 3 or not valid[inside].all():
        return np.nan
    cont = f0 + (f1 - f0) * (wl[inside] - x0) / (x1 - x0)
    return float(np.trapezoid(1.0 - flux[inside] / cont, wl[inside]))


def shallow_silicon_mask(
    wl: "npt.NDArray[Any]",
    amp: "npt.NDArray[Any]",
    phase: "npt.NDArray[Any]",
    valid: "npt.NDArray[Any]",
    *,
    max_phase: float = 5.0,
    max_ew_5972: float = 30.0,
    max_ew_6355: float = 70.0,
) -> "tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]":
    """Branch+06 shallow-silicon classification from the spectra in the data.

    ``wl``, ``amp`` and ``valid`` are ``(sn, spec, wl)`` (``wl`` may be
    broadcastable), ``phase`` is ``(sn, spec, 1)``. Returns ``(is_shallow,
    measured)``, both ``(sn,)``; ``is_shallow`` is only meaningful where
    ``measured``. Assumes a rest-frame wavelength grid, as in the data step."""
    wl = np.broadcast_to(wl, amp.shape)
    phase = np.broadcast_to(phase, amp.shape[:2] + (1,))[..., 0]
    n_sn = amp.shape[0]
    is_shallow = np.zeros(n_sn, dtype=bool)
    measured = np.zeros(n_sn, dtype=bool)
    for sn in range(n_sn):
        for spec in np.argsort(np.abs(np.where(np.isfinite(phase[sn]), phase[sn], np.inf))):
            if not np.abs(phase[sn, spec]) <= max_phase:
                break
            v = valid[sn, spec] & np.isfinite(amp[sn, spec])
            ew5972 = _pseudo_ew(wl[sn, spec], amp[sn, spec], v, _SI5972_EDGES)
            ew6355 = _pseudo_ew(wl[sn, spec], amp[sn, spec], v, _SI6355_EDGES)
            if np.isfinite(ew5972) and np.isfinite(ew6355):
                measured[sn] = True
                is_shallow[sn] = ew5972 < max_ew_5972 and ew6355 < max_ew_6355
                break
    return is_shallow, measured


class DispersionPlotter(Plotter):
    @staticmethod
    def plot_dispersion(
        data: "LazySNPAEData",
        hmcs: "list[PosteriorStepResult]",
        model: "PosteriorModel",
        config: "DispersionPlot",
        *,
        fig: "Figure | None" = None,
        ax: "tuple[tuple[Axis | None, Axis | None, Axis | None, Axis | None], tuple[Axis | None, Axis | None, Axis | None, Axis | None], tuple[Axis, Axis, Axis, Axis]] | None" = None,
        twins: "pd.DataFrame | None" = None,
        legacy: "dict[str, npt.NDArray[Any]] | None" = None,
        force: bool = False,
        mask: "npt.NDArray[float] | None" = None,
        sn_mask: "npt.NDArray[float] | None" = None,
        spec_mask: "npt.NDArray[float] | None" = None,
        wl_mask: "npt.NDArray[float] | None" = None,
    ) -> (
        tuple[
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float] | None,
            tuple[float, float, float, float] | None,
            tuple[float, float, float, float],
        ]
        | None
    ):
        pae_redshift = data.redshift[:, 0, 0]
        pae_order = np.argsort(pae_redshift)
        (
            wl,
            amp,
            sig,
            sn_name,
            time,
            input_mask,
            _input_sn_mask,
            _input_spec_mask,
            _input_wl_mask,
        ) = SpectraPlotter.prep(
            data,
            config,
            mask=mask,
            sn_mask=sn_mask,
            spec_mask=spec_mask,
            wl_mask=wl_mask,
            phase=True,
        )
        input_mask &= model.data_spectra_mask | model.data_phot_mask

        pae_names = sn_name[:, 0, 0][pae_order]
        if twins is not None:
            sort = np.argsort(pae_names)

            twins_names = twins.snf_name
            twins_intersection = set(pae_names) & set(twins_names)
            if len(twins_intersection) == 0:
                twins = None
        if legacy is not None:
            legacy_names = legacy["names"]

            legacy_intersection = set(pae_names) & set(legacy_names)
            if len(legacy_intersection) == 0:
                legacy = None

        do_twins = twins is not None
        do_legacy = legacy is not None

        n_rows = 2
        n_cols = 2 * (1 + (1 if do_twins else 0) + (1 if do_legacy else 0))

        handles = []

        if fig is None:
            fig = Plotter.figure()
        if ax is None:
            ind = 1

            if do_twins:
                twins_spectra_ax = Plotter.axis(fig, n_rows, n_cols, ind)
                twins_spectra_ax.tick_params("x", labelbottom=False, bottom=False)
                ind += 1

                twins_spectra_hist_ax = Plotter.axis(
                    fig,
                    n_rows,
                    n_cols,
                    ind,
                    sharey=twins_spectra_ax,
                )
                twins_spectra_hist_ax.tick_params("x", labelbottom=False, bottom=False)
                twins_spectra_hist_ax.tick_params("y", labelleft=False, left=False)
                ind += 1
            else:
                twins_spectra_ax = None
                twins_spectra_hist_ax = None

            if do_legacy:
                legacy_spectra_ax = Plotter.axis(
                    fig,
                    n_rows,
                    n_cols,
                    ind,
                    sharey=twins_spectra_hist_ax if do_twins else None,
                )
                legacy_spectra_ax.tick_params(
                    "x",
                    labelbottom=False,
                    bottom=False,
                )
                legacy_spectra_ax.tick_params(
                    "y",
                    labelleft=not do_twins,
                    left=not do_twins,
                )
                ind += 1

                legacy_spectra_hist_ax = Plotter.axis(
                    fig,
                    n_rows,
                    n_cols,
                    ind,
                    sharey=legacy_spectra_ax,
                )
                legacy_spectra_hist_ax.tick_params("x", labelbottom=False, bottom=False)
                legacy_spectra_hist_ax.tick_params("y", labelleft=False, left=False)
                ind += 1
            else:
                legacy_spectra_ax = None
                legacy_spectra_hist_ax = None

            spectra_ax = Plotter.axis(
                fig,
                n_rows,
                n_cols,
                ind,
                sharey=legacy_spectra_hist_ax
                if do_legacy
                else twins_spectra_hist_ax
                if do_twins
                else None,
            )
            spectra_ax.tick_params(
                "x",
                labelbottom=False,
                bottom=False,
            )
            spectra_ax.tick_params(
                "y",
                labelleft=not (do_twins or do_legacy),
                left=not (do_twins or do_legacy),
            )
            ind += 1

            spectra_hist_ax = Plotter.axis(
                fig,
                n_rows,
                n_cols,
                ind,
                sharey=spectra_ax,
            )
            spectra_hist_ax.tick_params("x", labelbottom=False, bottom=False)
            spectra_hist_ax.tick_params("y", labelleft=False, left=False)
            ind += 1

            if do_twins:
                twins_pull_ax = Plotter.axis(
                    fig,
                    n_rows,
                    n_cols,
                    ind,
                    sharex=twins_spectra_ax,
                )
                ind += 1

                twins_pull_hist_ax = Plotter.axis(
                    fig,
                    n_rows,
                    n_cols,
                    ind,
                    sharey=twins_pull_ax,
                    sharex=spectra_hist_ax,
                )
                twins_pull_hist_ax.tick_params("y", labelleft=False, left=False)
                ind += 1
            else:
                twins_pull_ax = None
                twins_pull_hist_ax = None

            if do_legacy:
                legacy_pull_ax = Plotter.axis(
                    fig,
                    n_rows,
                    n_cols,
                    ind,
                    sharex=legacy_spectra_ax,
                    sharey=twins_pull_hist_ax if do_twins else None,
                )
                legacy_pull_ax.tick_params(
                    "y", labelleft=not do_twins, left=not do_twins
                )
                ind += 1

                legacy_pull_hist_ax = Plotter.axis(
                    fig,
                    n_rows,
                    n_cols,
                    ind,
                    sharey=legacy_pull_ax,
                    sharex=spectra_hist_ax,
                )
                legacy_pull_hist_ax.tick_params("y", labelleft=False, left=False)
                ind += 1
            else:
                legacy_pull_ax = None
                legacy_pull_hist_ax = None

            pull_ax = Plotter.axis(
                fig,
                n_rows,
                n_cols,
                ind,
                sharex=spectra_ax,
                sharey=legacy_pull_hist_ax
                if do_legacy
                else twins_pull_hist_ax
                if do_twins
                else None,
            )
            pull_ax.tick_params(
                "y",
                labelleft=not (do_twins or do_legacy),
                left=not (do_twins or do_legacy),
            )
            ind += 1

            pull_hist_ax = Plotter.axis(
                fig,
                n_rows,
                n_cols,
                ind,
                sharey=pull_ax,
                sharex=spectra_hist_ax,
            )
            pull_hist_ax.tick_params("y", labelleft=False, left=False)
            ind += 1

            fig.get_layout_engine().set(wspace=0, hspace=0, w_pad=0 / 72, h_pad=0 / 72)

            ax = (
                (
                    twins_spectra_ax,
                    twins_spectra_hist_ax,
                    twins_pull_ax,
                    twins_pull_hist_ax,
                ),
                (
                    legacy_spectra_ax,
                    legacy_spectra_hist_ax,
                    legacy_pull_ax,
                    legacy_pull_hist_ax,
                ),
                (spectra_ax, spectra_hist_ax, pull_ax, pull_hist_ax),
            )
        else:
            (
                (
                    twins_spectra_ax,
                    twins_spectra_hist_ax,
                    twins_pull_ax,
                    twins_pull_hist_ax,
                ),
                (
                    legacy_spectra_ax,
                    legacy_spectra_hist_ax,
                    legacy_pull_ax,
                    legacy_pull_hist_ax,
                ),
                (spectra_ax, spectra_hist_ax, pull_ax, pull_hist_ax),
            ) = ax

        twins_ax = ax[0]
        legacy_ax = ax[1]
        pae_ax = ax[2]

        if do_twins:
            fig, twins_spectra_ax, _hline = Plotter.axhline(
                0, fig=fig, ax=twins_spectra_ax, color="black"
            )
            fig, twins_spectra_hist_ax, _hline = Plotter.axhline(
                0, fig=fig, ax=twins_spectra_hist_ax, color="black"
            )

        if do_legacy:
            fig, legacy_spectra_ax, _hline = Plotter.axhline(
                0, fig=fig, ax=legacy_spectra_ax, color="black"
            )
            fig, legacy_spectra_hist_ax, _hline = Plotter.axhline(
                0, fig=fig, ax=legacy_spectra_hist_ax, color="black"
            )

        fig, spectra_ax, _hline = Plotter.axhline(
            0, fig=fig, ax=spectra_ax, color="black"
        )
        fig, spectra_hist_ax, _hline = Plotter.axhline(
            0, fig=fig, ax=spectra_hist_ax, color="black"
        )

        savepath = (config.savepath or Path()) / f"{config.name}.{config.ext}"
        if savepath.exists() and not force:
            Plotter.close(fig, None)
            return None

        # Determine which spectra to keep
        # Will mask out any spectrum without at least one masked wavelength within the valid wavelength range
        mask_spec = np.any(input_mask, axis=-1)

        # Determine which SNe to keep
        # Will mask out any SN with *no* unmasked spectra
        mask_sn = np.any(mask_spec, axis=-1)

        pae_redshift = pae_redshift[pae_order]
        pae_redshift_error = (pae_redshift * 3e5 + 300.0) / 3e5
        pae_magshift_error = abs(-5 * np.log10(pae_redshift / pae_redshift_error))

        pae_mask = mask_sn[pae_order]
        pae_r_hat = []

        pae_us = []
        pae_u_errs_lower = []
        pae_u_stds = []
        pae_u_errs_upper = []

        pae_amplitudes = []
        pae_amplitude_errs_lower = []
        pae_amplitude_stds = []
        pae_amplitude_errs_upper = []
        for i, hmc in enumerate(hmcs):
            pae_r_hat.append(hmc.hmc.r_hat)
            us = []
            u_errs_lower = []
            u_stds = []
            u_errs_upper = []

            amplitudes = []
            amplitude_errs_lower = []
            amplitude_stds = []
            amplitude_errs_upper = []
            for sn in range(hmc.hmc.samples.shape[-2]):
                name = f"{i}_{sn}"
                delta_m = hmc.hmc.samples[..., sn, 0]
                u_delta_av = hmc.hmc.samples[..., sn, 2]
                u1 = hmc.hmc.samples[..., sn, 3]
                u2 = hmc.hmc.samples[..., sn, 4]
                u3 = hmc.hmc.samples[..., sn, 5]
                log_prob = hmc.hmc.log_prob[:, sn]
                u_lower = []
                u_center = []
                u_upper = []
                for u in [u_delta_av, u1, u2, u3]:
                    lo, ce, up = max_central(u, weight=log_prob)
                    u_lower.append(lo)
                    u_center.append(ce)
                    u_upper.append(up)
                u_lower = np.array(u_lower)
                u_center = np.array(u_center)
                u_upper = np.array(u_upper)
                us.append(u_center)
                u_errs_lower.append(u_lower)
                u_stds.append(0.5 * (u_upper - u_lower))
                u_errs_upper.append(u_upper)

                lower, center, upper = max_central(delta_m, weight=log_prob)
                amplitudes.append(center)
                amplitude_errs_lower.append(lower)
                amplitude_stds.append(0.5 * (upper - lower))
                amplitude_errs_upper.append(upper)
            pae_us.append(np.array(us))
            pae_u_errs_lower.append(np.array(u_errs_lower))
            pae_u_stds.append(np.array(u_stds))
            pae_u_errs_upper.append(np.array(u_errs_upper))

            pae_amplitudes.append(np.array(amplitudes))
            pae_amplitude_errs_lower.append(np.array(amplitude_errs_lower))
            pae_amplitude_stds.append(np.array(amplitude_stds))
            pae_amplitude_errs_upper.append(np.array(amplitude_errs_upper))

        pae_amplitudes = np.vstack(pae_amplitudes)[..., pae_order]
        pae_amplitude_errs_lower = np.vstack(pae_amplitude_errs_lower)[..., pae_order]
        pae_amplitude_stds = np.vstack(pae_amplitude_stds)[..., pae_order]
        pae_amplitude_errs_upper = np.vstack(pae_amplitude_errs_upper)[..., pae_order]

        if config.reduce == "mean":
            pae_us = np.vstack(
                [
                    np.mean(hmc.hmc.samples[..., 2:], axis=0, keepdims=True)
                    for hmc in hmcs
                ],
            )[..., pae_order, :]

            pae_amplitudes = np.vstack(
                [
                    np.mean(hmc.hmc.samples[..., 0], axis=0, keepdims=True)
                    for hmc in hmcs
                ],
            )[..., pae_order]

            pae_amplitude_stds = np.vstack(
                [
                    np.std(hmc.hmc.samples[..., 0], axis=0, keepdims=True)
                    for hmc in hmcs
                ],
            )[..., pae_order]
        elif config.reduce == "median":
            pae_us = np.vstack(
                [
                    np.median(hmc.hmc.samples[..., 2:], axis=0, keepdims=True)
                    for hmc in hmcs
                ],
            )[..., pae_order, :]

            pae_amplitudes = np.vstack(
                [
                    np.median(hmc.hmc.samples[..., 0], axis=0, keepdims=True)
                    for hmc in hmcs
                ],
            )[..., pae_order]

            pae_amplitude_stds = np.vstack(
                [
                    np.std(hmc.hmc.samples[..., 0], axis=0, keepdims=True)
                    for hmc in hmcs
                ],
            )[..., pae_order]

        pae_weights = 1 / np.clip(pae_amplitude_stds * pae_amplitude_stds, 1e-7, np.inf)
        pae_weighted_sum = pae_weights.sum(axis=0)
        pae_weighted_amplitudes = (pae_weights * pae_amplitudes).sum(
            axis=0
        ) / pae_weighted_sum
        pae_weighted_amplitude_errs_lower = (
            pae_weights * pae_amplitude_errs_lower
        ).sum(axis=0) / pae_weighted_sum
        pae_weighted_amplitude_errs_lower = np.sqrt(
            pae_weighted_amplitude_errs_lower * pae_weighted_amplitude_errs_lower
            + pae_magshift_error * pae_magshift_error
        )
        pae_weighted_amplitude_errs_upper = (
            pae_weights * pae_amplitude_errs_upper
        ).sum(axis=0) / pae_weighted_sum
        pae_weighted_amplitude_errs_upper = np.sqrt(
            pae_weighted_amplitude_errs_upper * pae_weighted_amplitude_errs_upper
            + pae_magshift_error * pae_magshift_error
        )

        pae_n_iter = len(hmcs)
        pae_n_eff = 1 if pae_n_iter == 1 else pae_n_iter / (pae_n_iter - 1)

        pae_weighted_variance = (
            (pae_weights * pae_amplitudes * pae_amplitudes).sum(axis=0)
            / pae_weighted_sum
        ) - (pae_weighted_amplitudes * pae_weighted_amplitudes)

        pae_weighted_deviations = np.sqrt(pae_n_eff * np.abs(pae_weighted_variance))

        pae_weighted_stds = np.sqrt(
            pae_weighted_deviations * pae_weighted_deviations
            + pae_magshift_error * pae_magshift_error
        )

        # === SNPAE Mask ===
        snpae_mask = np.isfinite(pae_weighted_amplitudes)

        if config.shallow_si is not None:
            is_shallow, measured = shallow_silicon_mask(
                wl,
                amp,
                time,
                input_mask,
                max_phase=config.shallow_si_max_phase,
                max_ew_5972=config.shallow_si_max_ew_5972,
                max_ew_6355=config.shallow_si_max_ew_6355,
            )
            is_shallow = is_shallow[pae_order]
            measured = measured[pae_order]
            flagged = measured & is_shallow
            # "exclude" masks only the SNe flagged shallow (as a PAE trained without them would),
            # keeping those measured as non-shallow AND those with no spectrum near max to measure.
            # "only" needs the measurement, so it keeps just the flagged SNe.
            keep = ~flagged if config.shallow_si == "exclude" else flagged
            print(
                f"Shallow Si: {np.count_nonzero(flagged)} shallow, "
                f"{np.count_nonzero(measured & ~is_shallow)} not, "
                f"{np.count_nonzero(~measured)} unmeasured "
                f"({'kept' if config.shallow_si == 'exclude' else 'dropped'})"
            )
            print("Shallow Si names", pae_names[measured & is_shallow])
            snpae_mask = snpae_mask & keep
            if np.count_nonzero(snpae_mask & pae_mask) == 0:
                # Nothing to plot (e.g. no shallow-Si SNe in this subset)
                print(f"shallow_si={config.shallow_si!r} leaves no SNe; skipping plot")
                Plotter.close(fig, None)
                return None

        # === UMask ===
        max_us = pae_us[0]
        u_mask = np.all(
            (max_us > model.u_latent_bounds[0]) & (max_us < model.u_latent_bounds[-1]),
            axis=-1,
        )
        # snpae_mask &= u_mask

        # === Peak Mask ===
        max_delta_p = hmcs[0].hmc.delta_p[
            np.argmin(
                np.abs(
                    hmcs[0].hmc.log_prob
                    - np.max(hmcs[0].hmc.log_prob, axis=0)[None, ...]
                ),
                axis=0,
            ),
            np.arange(hmcs[0].hmc.delta_p.shape[-1]),
        ]
        phase = (
            model.data.phase
            + (max_delta_p * (model.max_phase - model.min_phase))[:, None, None]
        )
        pae_peak_phase = phase[
            np.arange(model.data.mask.shape[0]),
            np.argmin(np.abs(phase)[..., 0], axis=-1),
            0,
        ][pae_order]
        peak_mask = np.abs(pae_peak_phase) < 5
        # snpae_mask &= peak_mask

        # === RHat Mask ===
        unmasked_r_hat = hmcs[0].hmc.r_hat[pae_order, ...]
        r_hat_mask = (
            np.isfinite(unmasked_r_hat) & model.sn_mask[pae_order][..., 0, 0][:, None]
        )
        pae_r_hat = np.where(r_hat_mask, unmasked_r_hat, np.zeros_like(unmasked_r_hat))
        flat_r_hat = pae_r_hat.ravel()
        median_r_hat = np.median(flat_r_hat)
        mad_r_hat = np.median(np.abs(flat_r_hat - median_r_hat))
        nmad_r_hat = 0.6745 * (pae_r_hat - median_r_hat) / mad_r_hat
        r_hat = np.max(nmad_r_hat, axis=-1)
        r_hat_mask = r_hat < np.quantile(r_hat[snpae_mask], 0.75) + 1.5 * (
            np.quantile(r_hat[snpae_mask], 0.75) - np.quantile(r_hat[snpae_mask], 0.25)
        )
        # snpae_mask &= r_hat_mask

        pae_twins_mask = np.ones_like(pae_mask, dtype=bool)
        pae_salt_mask = np.ones_like(pae_mask, dtype=bool)
        if twins is not None:
            pae_twins_mask = np.zeros_like(pae_mask, dtype=bool)
            pae_salt_mask = np.zeros_like(pae_mask, dtype=bool)
            twins_names = twins.snf_name
            pae_intersection = set(pae_names) & set(twins_names)
            for name in pae_intersection:
                ind = np.argwhere(pae_names == name)[0]
                df = twins[twins.snf_name == name]
                pae_twins_mask[ind] = df.mask_twins.astype(bool)
                pae_salt_mask[ind] = df.mask_salt.astype(bool)
            print(
                "SNPAE",
                pae_names[np.logical_not(pae_twins_mask & snpae_mask) & snpae_mask],
            )
            print(
                "Twins",
                pae_names[np.logical_not(pae_twins_mask & snpae_mask) & pae_twins_mask],
            )

        def _plot(
            x: "npt.NDArray[Any]",
            y: "npt.NDArray[Any]",
            yerr: "npt.NDArray[Any]",
            mask: "npt.NDArray[Any] | None",
            fig: "Figure",
            ax: "tuple[Axis, Axis, Axis, Axis]",
            color: str,
            alpha: float,
            title: str,
            residual_bins: "npt.NDArray[float]",
            pull_bins: "npt.NDArray[float]",
            yerr_lower: "npt.NDArray[Any] | None" = None,
            yerr_upper: "npt.NDArray[Any] | None" = None,
            names: "npt.NDArray[Any] | None" = None,
            tmp: bool = False,
        ) -> tuple[
            "Figure",
            tuple[
                "Axis",
                "Axis",
                "Axis",
                "Axis",
            ],
            tuple[float, float, float, float],
        ]:
            (
                s_ax,
                s_h_ax,
                p_ax,
                p_h_ax,
            ) = ax

            if mask is None:
                mask = np.isfinite(y)
            mask = mask.astype(bool)
            x = x[mask]
            y = y[mask]
            yerr = yerr[mask]
            if yerr_lower is not None and yerr_upper is not None:
                yerr_lower = yerr_lower[mask]
                yerr_upper = yerr_upper[mask]

            pull_y = np.abs(y)
            pull_yerr = yerr
            if yerr_lower is not None and yerr_upper is not None:
                pull_yerr = np.abs(np.where(y > 0, yerr_lower, yerr_upper))
                yerr = (yerr_lower, yerr_upper)

            if names is None:
                names = pae_names
            names = names[mask]

            w_rms_jackknife = jackknife_resample(y, np.std)
            n = len(w_rms_jackknife)
            if tmp:
                rms_sort = np.argsort(w_rms_jackknife)
                rms_ = {}
                for i, rms in enumerate(w_rms_jackknife[rms_sort]):
                    if rms not in rms_:
                        rms_[rms] = []
                    rms_[rms].append(names[rms_sort][i])
                print("rms")
                pp(rms_)

            # Error = bootstrap sample error combined with the per-SN errors
            # propagated through the RMS. The jackknife is only used to rank
            # SNe by influence above, as it is unstable for the NMAD's median.
            w_rms = np.std(y)
            w_rms_std = np.sqrt(
                np.sum(((y - np.mean(y)) * pull_yerr) ** 2, axis=0)
            ) / np.sqrt(np.sum((y - np.mean(y)) ** 2, axis=0))
            w_rms_std = np.sqrt(
                np.std(bootstrap_resample(y, np.std)) ** 2 + w_rms_std**2 / n
            )

            k = 1.4826

            def nmad_fn(a: "npt.NDArray[Any]") -> float:
                return k * np.median(np.abs(a - np.median(a, axis=0)))

            w_nmad_jackknife = jackknife_resample(y, nmad_fn)
            n = len(w_nmad_jackknife)
            if tmp:
                nmad_sort = np.argsort(w_nmad_jackknife)
                nmad_ = {}
                for i, nmad in enumerate(w_nmad_jackknife[nmad_sort]):
                    if nmad not in nmad_:
                        nmad_[nmad] = []
                    nmad_[nmad].append(names[nmad_sort][i])
                print("nmad")
                pp(nmad_)

            med = np.median(y, axis=0)
            d = np.abs(y - med)
            idx = np.argmin(np.abs(d - np.median(d, axis=0)), axis=0)

            w_nmad = k * np.median(d, axis=0)
            w_nmad_std = k * np.take_along_axis(pull_yerr, idx[None], axis=0)[0]
            w_nmad_std = np.sqrt(
                np.std(bootstrap_resample(y, nmad_fn)) ** 2 + w_nmad_std**2 / n
            )

            fig, s_ax, ebar = Plotter.errorbar(
                x,
                y,
                yerr=yerr,
                fig=fig,
                ax=s_ax,
                color=color,
                alpha=alpha,
                label=f"{title}\n{np.size(y)} SN\nRMS: {w_rms:.3f}±{w_rms_std:.3f}\nNMAD: {w_nmad:.3f}±{w_nmad_std:.3f}",
            )
            handles.append(ebar)
            fig, s_h_ax, _hist = Plotter.hist(
                y,
                bins=residual_bins,
                norm=True,
                orientation="horizontal",
                fig=fig,
                ax=s_h_ax,
                color=color,
                alpha=alpha,
            )

            fig, p_ax, _hline = Plotter.axhline(1, color="black", fig=fig, ax=p_ax)
            fig, p_h_ax, _hline = Plotter.axhline(1, color="black", fig=fig, ax=p_h_ax)
            fig, p_ax, _ebar = Plotter.errorbar(
                x,
                pull_y / pull_yerr,
                fig=fig,
                ax=p_ax,
                color=color,
                alpha=alpha,
            )
            fig, p_h_ax, _hist = Plotter.hist(
                pull_y / pull_yerr,
                bins=pull_bins,
                norm=True,
                orientation="horizontal",
                fig=fig,
                ax=p_h_ax,
                color=color,
                alpha=alpha,
            )

            return (
                fig,
                (
                    s_ax,
                    s_h_ax,
                    p_ax,
                    p_h_ax,
                ),
                (w_rms, w_rms_std, w_nmad, w_nmad_std),
            )

        pae_x = pae_redshift
        pae_y = pae_weighted_amplitudes
        pae_yerr = pae_weighted_stds
        pae_yerr_lower = pae_weighted_amplitude_errs_lower
        pae_yerr_upper = pae_weighted_amplitude_errs_upper
        no_plot_mask = None
        sn_plot_mask = pae_mask
        snpae_plot_mask = snpae_mask
        twins_plot_mask = pae_twins_mask
        salt_plot_mask = pae_salt_mask
        combined_plot_mask = pae_mask & snpae_mask & pae_twins_mask & pae_salt_mask
        if np.count_nonzero(combined_plot_mask) == 0:
            combined_plot_mask = pae_mask & snpae_mask

        residual_max = np.log10(np.max(np.abs(pae_y[combined_plot_mask])))
        residual_scale_min = np.floor(residual_max)
        residual_scale_max = np.ceil(residual_max)
        residual_scale = 10 ** (
            residual_scale_min
            if np.abs(10**residual_max - 10**residual_scale_min)
            < np.abs(10**residual_max - 10**residual_scale_max)
            else residual_scale_max
        )
        residual_step = (
            10
            ** (
                residual_scale_min
                if np.abs(10**residual_max - 10**residual_scale_min)
                < 2 * np.abs(10**residual_max - 10**residual_scale_max)
                else residual_scale_max - np.log10(2)
            )
            / 4
        )

        if residual_step == 0:
            Plotter.close(fig, None)
            return None

        residual_bins = np.arange(
            -5 * residual_scale - 0.5 * residual_step,
            5 * residual_scale + 1.5 * residual_step,
            residual_step,
        )

        pull_y = np.abs(pae_y)
        sort_y = np.argsort(pull_y[combined_plot_mask])
        print("delta_m")
        pp(
            dict(
                zip(
                    [float(delta_m) for delta_m in pull_y[combined_plot_mask][sort_y]],
                    pae_names[combined_plot_mask][sort_y],
                    strict=True,
                )
            ),
        )

        yerr = np.where(pae_y > 0, pae_yerr_lower, pae_yerr_upper)
        pull_yerr = np.abs(yerr)
        sort_pull = np.argsort((pull_y / pull_yerr)[combined_plot_mask])
        print("pull")
        pp(
            dict(
                zip(
                    [
                        float(pull)
                        for pull in (pull_y / pull_yerr)[combined_plot_mask][sort_pull]
                    ],
                    pae_names[combined_plot_mask][sort_pull],
                    strict=True,
                )
            ),
        )

        max_pull = np.max((pull_y / pull_yerr)[combined_plot_mask])
        pull_max = np.log10(max_pull)
        pull_scale_min = np.floor(pull_max)
        pull_scale_max = np.ceil(pull_max)
        pull_scale = 10 ** (
            pull_scale_min
            if np.abs(10**pull_max - 10**pull_scale_min)
            < np.abs(10**pull_max - 10**pull_scale_max)
            else pull_scale_max
        )
        pull_step = (10**pull_scale_min) / 4

        pull_bins = np.arange(
            0 - 0.5 * pull_step, 5 * pull_scale + 1.5 * pull_step, pull_step
        )

        if twins is not None:
            sort = np.argsort(pae_names)

            twins_names = twins.snf_name
            twins_intersection = set(pae_names) & set(twins_names)
            if len(twins_intersection) == 0:
                twins = None
        if twins is not None:
            twins_mask = np.zeros_like(twins_names, dtype=np.int32)
            twins_pae_mask = np.zeros_like(pae_names, dtype=np.int32)
            for name in twins_intersection:
                ind = np.argwhere(twins_names == name)[0]
                twins_mask[ind] = 1
                ind = np.argwhere(pae_names == name)[0]
                twins_pae_mask[ind] = 1
            twins_mask = twins_mask.astype(bool)
            twins_pae_mask = twins_pae_mask.astype(bool)[sort]

            pae_twins = sort[twins_pae_mask]

            twins_redshift = pae_redshift[pae_twins]
            twins_order = np.argsort(twins_redshift)
            twins_redshift = twins_redshift[twins_order]
            twins_redshift_error = (twins_redshift * 3e5 + 300.0) / 3e5
            twins_magshift_error = abs(
                -5 * np.log10(twins_redshift / twins_redshift_error)
            )

            pae_twins = pae_twins[twins_order]

            twins_names = twins.snf_name.to_numpy()[twins_mask][twins_order]

            twins_amplitudes = twins.hr_rbtl_twins.to_numpy()[twins_mask][
                ..., twins_order
            ][None, ...]
            # Total error: measurement plus peculiar velocity
            twins_amplitude_stds = np.hypot(
                twins.hr_rbtl_err.to_numpy(), twins.hr_pec_vel_err.to_numpy()
            )[twins_mask][..., twins_order][None, ...]

            twins_weights = 1 / (twins_amplitude_stds * twins_amplitude_stds)
            twins_weighted_sum = twins_weights.sum(axis=0)
            twins_weighted_amplitudes = (twins_weights * twins_amplitudes).sum(
                axis=0
            ) / twins_weighted_sum

            twins_n_eff = 1

            twins_weighted_variance = (
                (twins_weights * twins_amplitudes * twins_amplitudes).sum(axis=0)
                / twins_weighted_sum
            ) - (twins_weighted_amplitudes * twins_weighted_amplitudes)

            twins_weighted_deviations = np.sqrt(
                twins_n_eff * np.abs(twins_weighted_variance)
            )

            twins_weighted_stds = np.sqrt(
                twins_weighted_deviations * twins_weighted_deviations
                + twins_magshift_error * twins_magshift_error
            )

            # === No Mask ===
            twins_x = twins_redshift
            twins_y = twins_weighted_amplitudes
            twins_yerr = twins_weighted_stds
            fig, twins_ax, _ = _plot(
                twins_x,
                twins_y,
                twins_yerr,
                no_plot_mask,
                fig,
                twins_ax,
                "black",
                0.25,
                "Twins No Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
                names=twins_names,
            )

            # === PAE Mask ===
            fig, twins_ax, _ = _plot(
                twins_x,
                twins_y,
                twins_yerr,
                sn_plot_mask[pae_twins],
                fig,
                twins_ax,
                "brown",
                0.25,
                "Twins PAE Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
                names=twins_names,
            )

            # === SNPAE Mask ===
            fig, twins_ax, _ = _plot(
                twins_x,
                twins_y,
                twins_yerr,
                snpae_plot_mask[pae_twins],
                fig,
                twins_ax,
                "orange",
                0.25,
                "Twins SNPAE Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
                names=twins_names,
            )

            if twins is not None:
                # === Twins Mask ===
                fig, twins_ax, _ = _plot(
                    twins_x,
                    twins_y,
                    twins_yerr,
                    twins_plot_mask[pae_twins],
                    fig,
                    twins_ax,
                    "blue",
                    0.25,
                    "Twins Twins Mask",
                    residual_bins=residual_bins,
                    pull_bins=pull_bins,
                    names=twins_names,
                )

                # === Salt Mask ===
                fig, twins_ax, _ = _plot(
                    twins_x,
                    twins_y,
                    twins_yerr,
                    salt_plot_mask[pae_twins],
                    fig,
                    twins_ax,
                    "purple",
                    0.25,
                    "Twins Salt Mask",
                    residual_bins=residual_bins,
                    pull_bins=pull_bins,
                    names=twins_names,
                )

            # === Combined Mask ===
            fig, twins_ax, _ = _plot(
                twins_x,
                twins_y,
                twins_yerr,
                combined_plot_mask[pae_twins],
                fig,
                twins_ax,
                "green",
                1,
                "Twins All Masks",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
                names=twins_names,
            )
            twins_pull_ax.set_xlabel("z")
            twins_pull_hist_ax.set_xlabel("PDF")

        if legacy is not None:
            legacy_mask = np.zeros_like(legacy_names, dtype=np.int32)
            for name in legacy_intersection:
                ind = np.argwhere(legacy_names == name)[0]
                legacy_mask[ind] = 1
            legacy_mask = legacy_mask.astype(bool)

            legacy_redshift = legacy["redshift"][legacy_mask]
            legacy_order = np.argsort(legacy_redshift)
            legacy_redshift = legacy_redshift[legacy_order]
            legacy_redshift_error = (legacy_redshift * 3e5 + 300.0) / 3e5
            legacy_magshift_error = abs(
                -5 * np.log10(legacy_redshift / legacy_redshift_error)
            )

            legacy_names = legacy["names"][legacy_mask][legacy_order]
            legacy_amplitudes = legacy["amplitude_mcmc"][legacy_mask][None, ...][
                ..., legacy_order
            ]
            legacy_amplitude_stds = legacy["amplitude_mcmc_err"][legacy_mask][
                None, ...
            ][..., legacy_order]

            legacy_weights = 1 / (legacy_amplitude_stds * legacy_amplitude_stds)
            legacy_weighted_sum = legacy_weights.sum(axis=0)
            legacy_weighted_amplitudes = (legacy_weights * legacy_amplitudes).sum(
                axis=0
            ) / legacy_weighted_sum

            legacy_n_eff = 1

            legacy_weighted_variance = (
                (legacy_weights * legacy_amplitudes * legacy_amplitudes).sum(axis=0)
                / legacy_weighted_sum
            ) - (legacy_weighted_amplitudes * legacy_weighted_amplitudes)

            legacy_weighted_deviations = np.sqrt(
                legacy_n_eff * np.abs(legacy_weighted_variance)
            )

            legacy_weighted_stds = np.sqrt(
                legacy_weighted_deviations * legacy_weighted_deviations
                + legacy_magshift_error * legacy_magshift_error
            )

            # === No Mask ===
            legacy_x = legacy_redshift
            legacy_y = legacy_weighted_amplitudes
            legacy_yerr = legacy_weighted_stds
            fig, legacy_ax, _ = _plot(
                legacy_x,
                legacy_y,
                legacy_yerr,
                no_plot_mask,
                fig,
                legacy_ax,
                "black",
                0.25,
                "Legacy No Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
            )

            # === PAE Mask ===
            fig, legacy_ax, _ = _plot(
                legacy_x,
                legacy_y,
                legacy_yerr,
                sn_plot_mask,
                fig,
                legacy_ax,
                "brown",
                0.25,
                "Legacy PAE Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
            )

            # === SNPAE Mask ===
            fig, legacy_ax, _ = _plot(
                legacy_x,
                legacy_y,
                legacy_yerr,
                snpae_plot_mask,
                fig,
                legacy_ax,
                "orange",
                0.25,
                "Legacy SNPAE Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
            )

            if twins is not None:
                # === Twins Mask ===
                fig, legacy_ax, _ = _plot(
                    legacy_x,
                    legacy_y,
                    legacy_yerr,
                    twins_plot_mask,
                    fig,
                    legacy_ax,
                    "blue",
                    0.25,
                    "Legacy Twins Mask",
                    residual_bins=residual_bins,
                    pull_bins=pull_bins,
                )

                # === Salt Mask ===
                fig, legacy_ax, _ = _plot(
                    legacy_x,
                    legacy_y,
                    legacy_yerr,
                    salt_plot_mask,
                    fig,
                    legacy_ax,
                    "purple",
                    0.25,
                    "Legacy Salt Mask",
                    residual_bins=residual_bins,
                    pull_bins=pull_bins,
                )

            # === Combined Mask ===
            fig, legacy_ax, _ = _plot(
                legacy_x,
                legacy_y,
                legacy_yerr,
                combined_plot_mask,
                fig,
                legacy_ax,
                "green",
                1,
                "Legacy All Masks",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
            )
            legacy_pull_ax.set_xlabel("z")
            legacy_pull_hist_ax.set_xlabel("PDF")

        # === No Mask ===
        fig, pae_ax, no_mask_stats = _plot(
            pae_x,
            pae_y,
            pae_yerr,
            no_plot_mask,
            fig,
            pae_ax,
            "black",
            0.25,
            "No Mask",
            residual_bins=residual_bins,
            pull_bins=pull_bins,
            yerr_lower=pae_yerr_lower,
            yerr_upper=pae_yerr_upper,
        )

        sn_mask_stats = None
        snpae_mask_stats = None
        twins_mask_stats = None
        salt_mask_stats = None

        # === PAE Mask ===
        fig, pae_ax, sn_mask_stats = _plot(
            pae_x,
            pae_y,
            pae_yerr,
            sn_plot_mask,
            fig,
            pae_ax,
            "brown",
            0.25,
            "Data Mask",
            residual_bins=residual_bins,
            pull_bins=pull_bins,
            yerr_lower=pae_yerr_lower,
            yerr_upper=pae_yerr_upper,
            tmp=True,
        )

        # === SNPAE Mask ===
        fig, pae_ax, snpae_mask_stats = _plot(
            pae_x,
            pae_y,
            pae_yerr,
            snpae_plot_mask,
            fig,
            pae_ax,
            "orange",
            0.25,
            "SNPAE Mask",
            residual_bins=residual_bins,
            pull_bins=pull_bins,
            yerr_lower=pae_yerr_lower,
            yerr_upper=pae_yerr_upper,
            tmp=True,
        )

        if twins is not None:
            # === Twins Mask ===
            fig, pae_ax, twins_mask_stats = _plot(
                pae_x,
                pae_y,
                pae_yerr,
                twins_plot_mask,
                fig,
                pae_ax,
                "blue",
                0.25,
                "Twins Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
                yerr_lower=pae_yerr_lower,
                yerr_upper=pae_yerr_upper,
            )

            # === Salt Mask ===
            fig, pae_ax, salt_mask_stats = _plot(
                pae_x,
                pae_y,
                pae_yerr,
                salt_plot_mask,
                fig,
                pae_ax,
                "purple",
                0.25,
                "Salt Mask",
                residual_bins=residual_bins,
                pull_bins=pull_bins,
                yerr_lower=pae_yerr_lower,
                yerr_upper=pae_yerr_upper,
            )

        # === Combined Mask ===
        fig, pae_ax, combined_mask_stats = _plot(
            pae_x,
            pae_y,
            pae_yerr,
            combined_plot_mask,
            fig,
            pae_ax,
            "green",
            1,
            "All Masks",
            residual_bins=residual_bins,
            pull_bins=pull_bins,
            yerr_lower=pae_yerr_lower,
            yerr_upper=pae_yerr_upper,
            tmp=True,
        )

        fig.suptitle((config.plot_kwargs or {}).get("title", config.name.capitalize()))
        if do_twins:
            twins_spectra_ax.set_ylim(
                -1.1 * np.abs((pae_y - yerr)[combined_plot_mask].min()),
                1.1 * np.abs(pae_y + yerr)[combined_plot_mask].max(),
            )
            twins_spectra_ax.set_ylabel("ΔM")
            twins_pull_ax.set_ylim(
                0,
                1.1 * np.abs(pae_y / yerr)[combined_plot_mask].max(),
            )
            twins_pull_ax.set_ylabel("Pull")
        elif do_legacy:
            legacy_spectra_ax.set_ylim(
                -1.1 * np.abs((pae_y - yerr)[combined_plot_mask].min()),
                1.1 * np.abs(pae_y + yerr)[combined_plot_mask].max(),
            )
            legacy_spectra_ax.set_ylabel("ΔM")
            legacy_pull_ax.set_ylim(
                0,
                1.1 * np.abs(pae_y / yerr)[combined_plot_mask].max(),
            )
            legacy_pull_ax.set_ylabel("Pull")
        else:
            spectra_ax.set_ylim(
                -1.1 * np.abs((pae_y - yerr)[combined_plot_mask].min()),
                1.1 * np.abs(pae_y + yerr)[combined_plot_mask].max(),
            )
            spectra_ax.set_ylabel("ΔM")
            pull_ax.set_ylim(
                0,
                1.1 * np.abs(pae_y / yerr)[combined_plot_mask].max(),
            )
            pull_ax.set_ylabel("Pull")

        pull_ax.set_xlabel("z")
        pull_hist_ax.set_xlabel("PDF")

        leg = spectra_hist_ax.legend(
            handles=handles, bbox_to_anchor=(1.0, 1.0), ncols=n_cols / 2
        )
        leg.set_in_layout(False)
        # Trigger a draw so that constrained layout is executed once
        # before we turn it off when printing....
        fig.canvas.draw()
        # We want the legend included in the bbox_inches='tight' calcs.
        leg.set_in_layout(True)
        # We don't want the layout to change at this point.
        fig.set_layout_engine("none")

        fig = Plotter.save(fig, savepath)
        Plotter.close(fig, [*ax[0], *ax[1], *ax[2]])

        return (
            no_mask_stats,
            sn_mask_stats,
            snpae_mask_stats,
            twins_mask_stats,
            salt_mask_stats,
            combined_mask_stats,
        )
