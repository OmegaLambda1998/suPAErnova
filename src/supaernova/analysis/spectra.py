from typing import TYPE_CHECKING, Literal
from pathlib import Path

import numpy as np
from numpy import typing as npt  # noqa: TC002
from pydantic import PositiveInt, NonNegativeInt  # noqa: TC002
from matplotlib.colors import to_rgba
from matplotlib.transforms import blended_transform_factory
from matplotlib.cm import ScalarMappable
from matplotlib.colors import SymLogNorm, LinearSegmentedColormap
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from supaernova.utils import pp, SNR

from .analysis import COLOURS, Plotter, AbstractPlot, scale_lightness

if TYPE_CHECKING:
    from typing import Any

    from supaernova.configs.steps.data import LazySNPAEData

    from .analysis import Axis, Figure


class SpectraPlot(AbstractPlot):
    filter: (
        dict[
            str,
            dict["Literal['min', 'max', 'equals', 'contains']", str | float],
        ]
        | None
    ) = None
    stack: bool = False
    # Restrict to the dispersion plot's SN sample (`analysis/masks.py`): SNe with data,
    # finite ΔM inside the ΔM support, and (with `twins`) Boone+21 mask_twins & mask_salt.
    # Applied by the posterior comparison, comparison_spectra, comparison_array, map and
    # (per-subset) hmc plots; give a selected plot its own `name`.
    select: bool = False
    # Boone+21 table (e.g. twins/boone21_sn.csv) relative to the data dir, for `select`
    twins: str | None = None


class SurfacePlot(SpectraPlot):
    """Options of `SpectraPlotter.plot_surface` (pseudo-3D wavelength-phase-amplitude)."""

    # Number of phase bins (or explicit bin edges) the spectra are merged into;
    # 0 keeps every spectrum of every SN as its own slice (use with `sn`)
    phase_bins: NonNegativeInt | list[float] = 20
    phase_range: tuple[float, float] | None = None
    ribbon: Literal["std", "sem", "none"] = "std"
    # Restrict to these SN names (default: all)
    sn: str | list[str] | None = None
    elev: float = 35.0
    azim: float = 45.0
    # Also draw the photometry (one point per band observation; merged means per phase bin)
    # Fixed amplitude (z) axis range so surfaces are comparable; None autoscales
    amplitude_range: tuple[float, float] | None = (0.0, 1.0)
    photometry: bool = True
    # Band names, in filter order (default: U B V R I for five bands, else "Band i")
    bands: list[str] | None = None


class ResidualSurfacePlot(SurfacePlot):
    """`SurfacePlot` of a model fit/reconstruction against the data."""

    # Also draw the surface of the residual (data - fit) as `<name>_residual`
    residual: bool = True
    # Fixed z range of the residual surface
    residual_range: tuple[float, float] = (-0.2, 0.2)


class SurfaceFitPlot(ResidualSurfacePlot):
    """`ResidualSurfacePlot` of a posterior fit; `reduce` picks the HMC sample used."""

    reduce: Literal["mean", "median", "max_central"] = "max_central"


class ComparisonPlot(SpectraPlot):
    base: str = ""
    base_wl: "npt.NDArray[int] | None" = None
    base_amp: "npt.NDArray[int] | None" = None
    base_sigma: "npt.NDArray[int] | None" = None
    base_mask: "npt.NDArray[int] | None" = None
    reduce: Literal["mean", "median", "max_central"] = "max_central"
    plot_base: bool = True


class ComparisonArrayPlot(ComparisonPlot):
    plot_best: bool = True
    plot_worst: bool = True
    plot_mean: bool = True
    plot_max_delta_m: bool = True
    plot_min_delta_m: bool = True
    plot_median: bool = True
    plot_max_delta_p: bool = True
    plot_min_delta_p: bool = True
    plot_names: list[str] | None = None
    plot_random: PositiveInt | Literal["auto", "none"] = "auto"


CONSTRAINTS = {
    "min": np.greater_equal,
    "max": np.less_equal,
    "equals": np.equal,
    "contains": lambda x, y: np.strings.find(x, y) != -1,
}


class SpectraPlotter(Plotter):
    @staticmethod
    def prep(
        data: "LazySNPAEData",
        config: "SpectraPlot",
        *,
        mask: "npt.NDArray[float] | None" = None,
        sn_mask: "npt.NDArray[float] | None" = None,
        spec_mask: "npt.NDArray[float] | None" = None,
        wl_mask: "npt.NDArray[float] | None" = None,
        spectra_mask: "npt.NDArray[float] | None" = None,
        phot_mask: "npt.NDArray[float] | None" = None,
        phase: bool = False,
    ) -> tuple[
        "npt.NDArray[float]",
        "npt.NDArray[float]",
        "npt.NDArray[float]",
        "npt.NDArray[str]",
        "npt.NDArray[float]",
        "npt.NDArray[bool]",
        "npt.NDArray[bool]",
        "npt.NDArray[bool]",
        "npt.NDArray[bool]",
    ]:
        wl = data.wavelength.copy()
        amplitude = data.amplitude.copy()
        sigma = data.sigma.copy()
        sn_name = data.sn_name.copy()
        time = data.phase.copy() if phase else data.time.copy()
        input_mask = (
            np.ones_like(data.mask, dtype=np.bool) if mask is None else mask.copy()
        )

        # Wavelength Range Mask
        input_wl_mask = np.ones_like(input_mask) if wl_mask is None else wl_mask.copy()

        if config.filter is not None:
            for key, constraints in config.filter.items():
                value = getattr(data, key)
                for comparison, constraint in constraints.items():
                    compare = CONSTRAINTS[comparison]
                    input_wl_mask &= compare(value, constraint)

        # Selected Spectra/Photometry Mask
        # A row can only be used if it was actually selected as a spectrum or
        # photometry point (e.g. the closest-to-peak spectrum when n_spectra=1) -
        # a row failing this can still pass mask/sn_mask/spec_mask/wl_mask (those
        # only check physical validity, not selection).
        input_spectra_mask = (
            data.spectra_mask.copy() if spectra_mask is None else spectra_mask.copy()
        )
        input_phot_mask = (
            data.phot_mask.copy() if phot_mask is None else phot_mask.copy()
        )

        data.clear()

        # Phase Range Mask
        input_spec_mask = (
            input_wl_mask.any(axis=-1, keepdims=True)
            if spec_mask is None
            else spec_mask.copy()
        )
        # Redshift Range Mask
        input_sn_mask = (
            input_spec_mask.any(axis=-2, keepdims=True)
            if sn_mask is None
            else sn_mask.copy()
        )

        input_spec_mask &= input_wl_mask.any(axis=-1, keepdims=True)
        input_sn_mask &= input_spec_mask.any(axis=-2, keepdims=True)
        input_mask &= input_sn_mask & input_spec_mask & input_wl_mask
        input_mask &= (input_spectra_mask | input_phot_mask).astype(np.bool)

        return (
            wl,
            amplitude,
            sigma,
            sn_name,
            time,
            input_mask,
            input_sn_mask,
            input_spec_mask,
            input_wl_mask,
        )

    @staticmethod
    def plot_spectra(
        data: "LazySNPAEData",
        config: "SpectraPlot",
        *args: "Any",
        fig: "Figure | None" = None,
        ax: "Axis | None" = None,
        force: bool = False,
        save: bool = True,
        mask: "npt.NDArray[bool] | None" = None,
        sn_mask: "npt.NDArray[bool] | None" = None,
        spec_mask: "npt.NDArray[bool] | None" = None,
        wl_mask: "npt.NDArray[bool] | None" = None,
        decorate: bool = True,
        offset: int = 0,
        phase: bool = True,
        stack: bool = False,
        shift: float = 0.0,
        shift_min: float | None = None,
        shift_max: float | None = None,
        **kwargs: "Any",
    ) -> tuple["Figure", "Axis"] | tuple[None, None]:
        savepath = (config.savepath or Path()) / f"{config.name}.{config.ext}"
        if savepath.exists() and not force:
            Plotter.close(fig, ax)
            return None, None
        (
            wl,
            amplitude,
            sigma,
            sn_name,
            time,
            input_mask,
            input_sn_mask,
            input_spec_mask,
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

        if stack:
            stacked_x = None
            stacked_y = None
            stacked_yerr = None

        if shift_max is None:
            shift_max = time[np.isfinite(time)].max()
        if shift_min is None:
            shift_min = time[np.isfinite(time)].min()

        def phase_shift(phase):
            return shift * (1 - ((phase - shift_min) / (shift_max - shift_min)))

        n_sn, n_spec, _n_wl = input_mask.shape

        y_max = -np.inf
        y_min = np.inf

        i = 0 + offset
        for sn in range(n_sn):
            t_last = -np.inf
            if input_sn_mask[sn, 0, 0]:
                colours = Plotter.colour_maps[i % len(Plotter.colour_maps)]
                i += 1
                fig, ax, _lines = Plotter.lines(
                    [],
                    [],
                    *args,
                    fig=fig,
                    ax=ax,
                    linestyle="-",
                    c=colours(0.5),
                    label=sn_name[sn, 0, 0]
                    if decorate
                    else None,  # + config.plot_kwargs.get("label", ""),
                    **kwargs,
                )
                for spec in range(n_spec):
                    if input_spec_mask[sn, spec, 0]:
                        c = colours(0.5)
                        ma = input_mask[sn, spec, :].astype(bool)
                        if np.count_nonzero(ma) != np.count_nonzero(
                            input_mask[sn, 0, :]
                        ):
                            continue
                        x = wl[sn, spec, :][ma]
                        y = amplitude[sn, spec, :][ma] + phase_shift(time[sn, spec, 0])
                        yerr = sigma[sn, spec, :][ma]
                        order = np.argsort(x)
                        x = x[order]
                        y = y[order]
                        yerr = yerr[order]
                        if y.size > 0:
                            y_max = max(
                                y_max, np.abs(y + yerr).max(), np.abs(y - yerr).max()
                            )
                            y_min = min(
                                y_min, np.abs(y + yerr).min(), np.abs(y - yerr).min()
                            )
                            if stack:
                                if stacked_x is None:
                                    stacked_x = x
                                if stacked_y is None:
                                    stacked_y = y - phase_shift(time[sn, spec, 0])
                                else:
                                    stacked_y += y - phase_shift(time[sn, spec, 0])
                                if stacked_yerr is None:
                                    stacked_yerr = yerr
                                else:
                                    stacked_yerr = np.sqrt(
                                        stacked_yerr * stacked_yerr + yerr * yerr
                                    )
                                continue

                            (
                                fig,
                                ax,
                                _ebar,
                            ) = Plotter.errorbar(
                                x,
                                y,
                                *args,
                                fig=fig,
                                ax=ax,
                                yerr=None if save else yerr,
                                linestyle="-",
                                marker="",
                                c=c,
                            )
                            # Last point
                            x_last, y_last = x[-1], y[-1]

                            # Blend: x in axes coords, y in data coords
                            trans = blended_transform_factory(
                                ax.transAxes, ax.transData
                            )

                            t = np.round(time[sn, spec, 0], decimals=1)

                            if phase and np.abs(t - t_last) > 0.5:
                                ax.text(
                                    1.02,
                                    y_last,
                                    f"{time[sn, spec, 0]:+.2f} Days",  # 1.02 puts it just outside right spine
                                    transform=trans,
                                    va="center",
                                )
                            t_last = t
                if stack:
                    (
                        fig,
                        ax,
                        _ebar,
                    ) = Plotter.errorbar(
                        stacked_x,
                        stacked_y,
                        *args,
                        fig=fig,
                        ax=ax,
                        yerr=None if save else stacked_yerr,
                        linestyle="-",
                        marker="",
                        c=c,
                    )
                    y_min = stacked_y.min()
                    y_max = stacked_y.max()

        ax.set_xlabel("Wavelength [Å]")
        ax.set_ylabel("Amplitude + offset")
        ax.set_title((config.plot_kwargs or {}).get("title", config.name.capitalize()))
        symlog_max = 10 + shift
        symlog_scale = 2
        if y_max > symlog_max:
            ax.set_yscale("symlog", linthresh=symlog_max, linscale=symlog_scale)
        if save:
            ax.set_ylim(0.95 * y_min, 1.05 * y_max)
        leg = ax.legend(bbox_to_anchor=(1.0, 1.0))
        leg.set_in_layout(False)
        # Trigger a draw so that constrained layout is executed once
        # before we turn it off when printing....
        fig.canvas.draw()
        # We want the legend included in the bbox_inches='tight' calcs.
        leg.set_in_layout(True)
        # We don't want the layout to change at this point.
        fig.set_layout_engine("none")
        if save:
            fig = Plotter.save(fig, savepath)
            Plotter.close(fig, ax)
            return None, None
        return fig, ax

    @staticmethod
    def plot_summary(
        data: "LazySNPAEData",
        config: "SpectraPlot",
        *args: "Any",
        fig: "Figure | None" = None,
        ax: "Axis | None" = None,
        force: bool = False,
        save: bool = True,
        mask: "npt.NDArray[float] | None" = None,
        sn_mask: "npt.NDArray[float] | None" = None,
        spec_mask: "npt.NDArray[float] | None" = None,
        wl_mask: "npt.NDArray[float] | None" = None,
        **kwargs: "Any",
    ) -> tuple["Figure", "Axis"] | tuple[None, None]:
        savepath = (config.savepath or Path()) / f"{config.name}.{config.ext}"
        if savepath.exists() and not force:
            Plotter.close(fig, ax)
            return None, None
        (
            wl,
            amplitude,
            sigma,
            _sn_name,
            _time,
            input_mask,
            input_sn_mask,
            input_spec_mask,
            input_wl_mask,
        ) = SpectraPlotter.prep(
            data,
            config,
            mask=mask,
            sn_mask=sn_mask,
            spec_mask=spec_mask,
            wl_mask=wl_mask,
        )

        # ~(~input_mask & input_wl_mask)
        # Extracts unmasked wavelengths from the valid wavelength range provided by wl_mask
        valid_wl_mask = np.logical_not(
            np.logical_and(np.logical_not(input_mask), input_wl_mask)
        )

        # Determine which spectra to keep
        # Will mask out any spectrum with at least one masked wavelength within the valid wavelength range
        mask_spec = np.logical_and(
            np.any(valid_wl_mask, axis=-1, keepdims=True), input_spec_mask
        )

        # Determine which SNe to keep
        # Will mask out any SN with *no* unmasked spectra
        mask_sn = np.logical_and(
            np.any(mask_spec, axis=-2, keepdims=True), input_sn_mask
        )

        summary_mask = np.logical_not(input_mask & mask_spec & mask_sn)
        x = np.ma.masked_array(wl, summary_mask).mean(axis=(0, 1))
        y = np.ma.masked_array(amplitude, summary_mask)
        yerr = np.ma.masked_array(sigma, summary_mask)

        # Mean
        scale = (~y.mask).sum(axis=(0, 1))
        y_mean = y.sum(axis=(0, 1)) / scale
        yerr_mean = np.ma.sqrt((yerr * yerr).sum(axis=(0, 1))) / scale
        y_var = ((y - y_mean) ** 2).sum(axis=(0, 1)) / scale
        y_std = np.sqrt(y_var)
        y_sem = np.sqrt(y_var / scale)

        order = np.argsort(x)
        x = x[order]
        y_mean = y_mean[order]
        y_std = y_std[order]
        yerr_mean = yerr_mean[order]
        fig, ax, ebar = Plotter.errorbar(
            x,
            y_mean,
            *args,
            fig=fig,
            ax=ax,
            yerr=yerr_mean,
            linestyle="-",
            zorder=10,
            **kwargs,
        )
        c = ebar.lines[0].get_color()
        fig, ax, _fill = Plotter.fill_between(
            x,
            y_mean - y_sem,
            y_mean + y_sem,
            *args,
            fig=fig,
            ax=ax,
            facecolor=to_rgba(c, alpha=0.5),
            edgecolor="none",
            zorder=5,
            **kwargs,
        )
        fig, ax, _fill = Plotter.fill_between(
            x,
            y_mean - y_std,
            y_mean + y_std,
            *args,
            fig=fig,
            ax=ax,
            facecolor=to_rgba(c, alpha=0.25),
            edgecolor=to_rgba(c, alpha=0.75),
            zorder=1,
            **kwargs,
        )
        label = (config.plot_kwargs or {}).get("label")
        if label is not None:
            fig, ax, _lines = Plotter.lines(
                [],
                [],
                *args,
                fig=fig,
                ax=ax,
                label=f"{label}\n(SNRSum={int(SNR(data))})",
                linestyle="-",
                c=c,
                **kwargs,
            )

        ax.set_xlabel("Wavelength [Å]")
        ax.set_ylabel("Amplitude")
        ax.set_title((config.plot_kwargs or {}).get("title", config.name.capitalize()))
        symlog_max = 10
        symlog_scale = 2
        if (
            np.abs(y_mean + y_std).max() > symlog_max
            or np.abs(y_mean - y_std).max() > symlog_max
        ):
            ax.set_yscale("symlog", linthresh=symlog_max, linscale=symlog_scale)
        leg = ax.legend(bbox_to_anchor=(1.0, 1.0))
        leg.set_in_layout(False)
        # Trigger a draw so that constrained layout is executed once
        # before we turn it off when printing....
        fig.canvas.draw()
        # We want the legend included in the bbox_inches='tight' calcs.
        leg.set_in_layout(True)
        # We don't want the layout to change at this point.
        fig.set_layout_engine("none")
        if save:
            fig = Plotter.save(fig, savepath)
            Plotter.close(fig, ax)
            return None, None
        return fig, ax

    @staticmethod
    def plot_surface(
        data: "LazySNPAEData",
        config: "SpectraPlot",
        *args: "Any",
        fig: "Figure | None" = None,
        ax: "Axis | None" = None,
        force: bool = False,
        save: bool = True,
        mask: "npt.NDArray[bool] | None" = None,
        sn_mask: "npt.NDArray[bool] | None" = None,
        spec_mask: "npt.NDArray[bool] | None" = None,
        wl_mask: "npt.NDArray[bool] | None" = None,
        sn: "str | list[str] | None" = None,
        phase_bins: "int | npt.ArrayLike | None" = -1,
        phase_range: tuple[float, float] | None = None,
        ribbon: "Literal['std', 'sem', 'none'] | None" = None,
        elev: float | None = None,
        azim: float | None = None,
        photometry: bool | None = None,
        amplitude_range: "tuple[float, float] | None" = (-1.0, -1.0),
        bands: list[str] | None = None,
        fit_amplitude: "npt.NDArray[float] | None" = None,
        residual: bool = False,
        residual_range: "tuple[float, float] | None" = None,
        **kwargs: "Any",
    ) -> tuple["Figure", "Axis"] | tuple[None, None]:
        """Pseudo-3D (wavelength, phase, amplitude) view of any set of SNe.

        Generalises `plot_spectra` / the SNPhotometry view (one SN, one line per
        spectrum) and `plot_summary` (all SNe/spectra merged into one mean ± std):
        spectra are grouped into phase bins, and each bin is drawn as the mean
        spectrum over every SN/spectrum in it, with a ±std (or ±sem) ribbon.

        - `sn` selects SNe by name (default: all). One SN with `phase_bins=None`
          draws each spectrum on its own: the single-SN pseudo-3D view.
        - `phase_bins=None` keeps every spectrum as its own slice (no merging in phase).
        - `fit_amplitude` (same shape as `data.amplitude`, e.g. a PAE reconstruction
          or a posterior fit) is drawn on the same slices as a narrower line over the
          broader data line, as in the SNPhotometry view.
        - `residual=True` (with `fit_amplitude`) draws the surface of data - fit instead,
          on a fixed `residual_range` z axis around a zero plane.
        - A single phase bin spanning the full range collapses the phase axis,
          giving `plot_summary`'s mean ± std.
        """
        savepath = (config.savepath or Path()) / f"{config.name}.{config.ext}"
        if savepath.exists() and not force:
            Plotter.close(fig, ax)
            return None, None
        # Explicit arguments override the config; `phase_bins=-1` means "from config".
        # 0 / None in either place means no phase merging.
        sn = sn if sn is not None else getattr(config, "sn", None)
        phase_range = phase_range or getattr(config, "phase_range", None)
        ribbon = ribbon or getattr(config, "ribbon", "std")
        elev = elev if elev is not None else getattr(config, "elev", 35.0)
        azim = azim if azim is not None else getattr(config, "azim", 45.0)
        photometry = (
            photometry if photometry is not None else getattr(config, "photometry", True)
        )
        bands = bands or getattr(config, "bands", None)
        if amplitude_range == (-1.0, -1.0):
            amplitude_range = getattr(config, "amplitude_range", (0.0, 1.0))
        if np.ndim(phase_bins) == 0 and phase_bins == -1:
            phase_bins = getattr(config, "phase_bins", 20)
        if np.ndim(phase_bins) == 0 and not phase_bins:
            phase_bins = None
        if residual:
            if fit_amplitude is None:
                msg = "A residual surface needs `fit_amplitude`"
                raise ValueError(msg)
            residual_range = residual_range or getattr(
                config, "residual_range", (-0.2, 0.2)
            )
        (
            wl,
            amplitude,
            _sigma,
            sn_name,
            phase,
            input_mask,
            input_sn_mask,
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

        if residual:
            amplitude = amplitude - np.broadcast_to(
                np.asarray(fit_amplitude, dtype=float), amplitude.shape
            )
            fit_amplitude = None
            amplitude_range = residual_range

        keep_sn = input_sn_mask[:, 0, 0].copy()
        if sn is not None:
            names = [sn] if isinstance(sn, str) else list(sn)
            keep_sn &= np.isin(sn_name[:, 0, 0], names)
            if not keep_sn.any():
                msg = f"None of {names} are in the data"
                raise ValueError(msg)

        base = input_mask.astype(bool) & keep_sn[:, None, None]
        base &= np.isfinite(amplitude) & np.isfinite(phase)
        if phase_range is not None:
            base &= (phase >= phase_range[0]) & (phase <= phase_range[1])
        phase_flat = np.broadcast_to(phase, base.shape)

        # Spectra rows vs photometry rows (a row is one or the other)
        spectra_rows = getattr(data, "spectra_mask", None)
        phot_rows = getattr(data, "phot_mask", None)
        valid = base & (
            np.broadcast_to(np.asarray(spectra_rows).astype(bool), base.shape)
            if spectra_rows is not None
            else True
        )
        # Photometry points: (band, wavelength, phase, amplitude)
        phot_valid = []
        eff = getattr(data, "effective_wavelength", None) if photometry else None
        if eff is not None and phot_rows is not None:
            eff = np.asarray(eff)
            is_phot = base & np.broadcast_to(np.asarray(phot_rows).astype(bool), base.shape)
            # The last channel is the "no band" catch-all
            phot_valid = [
                is_phot & (eff[..., a] > 0) for a in range(max(eff.shape[-1] - 1, 0))
            ]
        has_phot = any(v.any() for v in phot_valid)
        if not valid.any() and not has_phot:
            msg = "No unmasked spectra or photometry to plot"
            raise ValueError(msg)

        # Common wavelength grid, as in plot_summary
        if valid.any():
            x = np.ma.masked_array(wl, ~valid).mean(axis=(0, 1)).filled(np.nan)
        else:
            x = np.sort(np.unique(wl[np.any(phot_valid, axis=0)]))
        wl_order = np.argsort(x) if valid.any() else np.arange(x.size)
        x = x[wl_order]

        # One group per slice: a phase bin, or (no binning) each spectrum of each SN
        phase_ref = valid if valid.any() else np.any(phot_valid, axis=0)
        if phase_bins is None:
            groups = [
                (valid[i, j], phase_flat[i, j][valid[i, j]].mean(), (i, j))
                for i, j in zip(*np.nonzero(valid.any(axis=-1)), strict=True)
            ]
            members = [(g[0][None, None, :], g[1], g[2]) for g in groups]
            n_per = [1] * len(members)
        else:
            edges = (
                np.linspace(
                    phase_flat[phase_ref | np.any(phot_valid, axis=0) if has_phot else phase_ref].min(),
                    phase_flat[phase_ref | np.any(phot_valid, axis=0) if has_phot else phase_ref].max(),
                    phase_bins + 1,
                )
                if np.ndim(phase_bins) == 0
                else np.asarray(phase_bins, dtype=float)
            )
            which = np.clip(np.digitize(phase_flat, edges) - 1, 0, len(edges) - 2)
            members = []
            n_per = []
            for b in range(len(edges) - 1):
                sel = valid & (which == b)
                if sel.any():
                    members.append((sel, phase_flat[sel].mean(), None))
                    n_per.append(int(sel.any(axis=-1).sum()))

        y_phase = np.array([ph for _, ph, _ in members])

        def slice_stats(amp):
            """Mean and spread of `amp` at each wavelength, for each slice."""
            y_mean = np.full((len(members), x.size), np.nan)
            y_err = np.zeros_like(y_mean)
            usable = valid & np.isfinite(amp)
            for k, (sel, _ph, idx) in enumerate(members):
                if idx is not None:
                    sel = np.zeros_like(valid)
                    sel[idx] = valid[idx]
                vals = np.ma.masked_array(amp, ~(sel & usable))
                count = (~vals.mask).sum(axis=(0, 1))
                mean = vals.sum(axis=(0, 1)) / np.maximum(count, 1)
                var = ((vals - mean) ** 2).sum(axis=(0, 1)) / np.maximum(count, 1)
                err = np.sqrt(var / np.maximum(count, 1)) if ribbon == "sem" else np.sqrt(var)
                ok = np.asarray(count > 0)
                y_mean[k] = np.where(ok, mean.filled(np.nan), np.nan)[wl_order]
                y_err[k] = np.where(ok, err.filled(0.0), 0.0)[wl_order]
            return y_mean, y_err

        y_mean, y_err = slice_stats(amplitude)
        fit = None if fit_amplitude is None else np.broadcast_to(np.asarray(fit_amplitude, dtype=float), amplitude.shape)
        y_fit = slice_stats(fit)[0] if fit is not None else None

        fig, ax = Plotter.init(fig, ax, ax_kwargs={"projection": "3d", "computed_zorder": False})
        base_colour = to_rgba(COLOURS[0])
        # Residual lines are coloured by signed residual, centred on 0: blue below, red above,
        # on a symmetric-log scale (linear within `linthresh`, logarithmic beyond) so small
        # residuals near 0 are resolved and large ones are compressed
        resid_lim = max(abs(v) for v in (residual_range or (0.2, 0.2)))
        resid_cmap = LinearSegmentedColormap.from_list(
            "residual",
            ["#08306b", "#2166ac", "#6baed6", "#c8c8c8", "#f4a261", "#d6392f", "#67000d"],
        )
        resid_norm = SymLogNorm(
            linthresh=resid_lim / 30, linscale=0.5, vmin=-resid_lim, vmax=resid_lim, base=10
        )
        span = np.ptp(y_phase) if y_phase.size else 0.0
        # Draw late phases first so earlier (front) slices sit on top, as the single-SN view
        for k in np.argsort(y_phase)[::-1]:
            frac = (y_phase.max() - y_phase[k]) / span if span > 0 else 0.5
            # Earliest phase is the base colour (lightest); later phases darken from it
            c = scale_lightness(base_colour, 1.0 - 0.55 * (1.0 - frac))
            ok = np.isfinite(y_mean[k])
            if not ok.any():
                continue
            xs, ys, lo, hi = x[ok], y_mean[k][ok], y_mean[k][ok] - y_err[k][ok], y_mean[k][ok] + y_err[k][ok]
            if ribbon != "none" and np.any(y_err[k] > 0):
                verts = [list(zip(xs, np.full_like(xs, y_phase[k]), hi, strict=True))
                         + list(zip(xs[::-1], np.full_like(xs, y_phase[k]), lo[::-1], strict=True))]
                ax.add_collection3d(
                    Poly3DCollection(
                        verts,
                        facecolor=to_rgba("0.5", 0.12) if residual else to_rgba(c, 0.25),
                        edgecolor="none",
                    )
                )
            if residual:
                # Colour each segment by its signed residual
                pts = np.column_stack((xs, np.full_like(xs, y_phase[k]), ys))
                segs = np.stack((pts[:-1], pts[1:]), axis=1)
                lc = Line3DCollection(segs, cmap=resid_cmap, norm=resid_norm, linewidth=1.2)
                lc.set_array(0.5 * (ys[:-1] + ys[1:]))
                ax.add_collection3d(lc)
            else:
                ax.plot(xs, np.full_like(xs, y_phase[k]), zs=ys, linewidth=2.2 if fit is not None else 0.8, c=c, **kwargs)
            if y_fit is not None:
                fok = np.isfinite(y_fit[k])
                if fok.any():
                    fc = scale_lightness(to_rgba("darkorange"), 1.0 - 0.45 * (1.0 - frac))
                    ax.plot(x[fok], np.full(fok.sum(), y_phase[k]), zs=y_fit[k][fok], linewidth=0.7, c=fc)

        n_phot = 0
        if has_phot:
            colours = ["indigo", "violet", "blue", "red", "orange"]
            n_bands = len(phot_valid)
            names = bands or (
                ["U", "B", "V", "R", "I"] if n_bands == 5 else [f"Band {i + 1}" for i in range(n_bands)]
            )
            for a, sel in enumerate(phot_valid):
                if not sel.any():
                    continue
                colour = colours[a % len(colours)] if n_bands <= len(colours) else f"C{a}"
                n_phot += int(sel.sum())
                px, py, pz = wl[sel], phase_flat[sel], amplitude[sel]
                merged = phase_bins is not None
                ax.scatter(
                    px, py, pz, c=colour, s=3 if merged else 8,
                    alpha=0.25 if merged else 1.0, label=names[a] if a < len(names) else None,
                    depthshade=False,
                )
                pfit = fit[sel] if fit is not None else None
                if merged:
                    # Mean of each band in each phase bin
                    pbin = np.clip(np.digitize(py, edges) - 1, 0, len(edges) - 2)
                    fit_line = []
                    for b in np.unique(pbin):
                        m = pbin == b
                        ax.scatter(
                            px[m].mean(), py[m].mean(), pz[m].mean(), c=colour, s=25,
                            edgecolors="black", linewidths=0.5, depthshade=False,
                        )
                        if pfit is not None and np.isfinite(pfit[m]).any():
                            fit_line.append((px[m].mean(), py[m].mean(), np.nanmean(pfit[m])))
                    if len(fit_line) > 1:
                        fl = np.array(fit_line)
                        ax.plot(fl[:, 0], fl[:, 1], zs=fl[:, 2], linewidth=0.8, c=colour)
                elif pfit is not None:
                    ok = np.isfinite(pfit)
                    ax.scatter(px[ok], py[ok], pfit[ok], c=colour, marker="x", s=10, linewidths=0.8, depthshade=False)
        if residual:
            cbar = fig.colorbar(
                ScalarMappable(norm=resid_norm, cmap=resid_cmap),
                ax=ax,
                shrink=0.6,
                pad=0.1,
                label="Residual (symlog scale)",
            )
            ticks = resid_lim * np.array([-1, -0.25, -0.05, 0, 0.05, 0.25, 1])
            cbar.set_ticks(ticks)
            cbar.set_ticklabels([f"{t:+.3g}" if t else "0" for t in ticks])
        if fit is not None:
            ax.plot([], [], [], linewidth=2.2, c=scale_lightness(base_colour, 0.7), label="Data")
            ax.plot([], [], [], linewidth=0.7, c="darkorange", label="Fit")
        if has_phot or fit is not None:
            ax.legend()

        n_sn = int(keep_sn.sum())
        ax.set_xlabel("Wavelength [Å]")
        ax.set_ylabel("Phase [Days]")
        ax.set_zlabel("Residual" if residual else "Amplitude")
        if amplitude_range is not None:
            ax.set_zlim(*amplitude_range)
        # White background with light grid, rather than matplotlib's grey panes
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            axis._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1.0)
        ax.set_xlim(np.nanmin(x), np.nanmax(x))
        if n_phot and not valid.any():
            ax.set_xlim(np.nanmin(wl[wl > 0]), np.nanmax(wl))
        ax.xaxis.set_inverted(True)
        if residual and y_phase.size:
            # Zero-residual reference plane
            gx = np.array([np.nanmin(x), np.nanmax(x)])
            gy = np.array([y_phase.min(), y_phase.max()])
            gx, gy = np.meshgrid(gx, gy)
            ax.plot_surface(gx, gy, np.zeros_like(gx), color="0.5", alpha=0.12, linewidth=0, shade=False)
        ax.view_init(elev=elev, azim=azim)
        title = (config.plot_kwargs or {}).get("title", config.name.capitalize())
        ax.set_title(f"{title} ({n_sn} SN, {int(sum(n_per))} slices)" if phase_bins is None else f"{title} ({n_sn} SN)")
        if save:
            fig = Plotter.save(fig, savepath)
            Plotter.close(fig, ax)
            return None, None
        return fig, ax

    @staticmethod
    def plot_comparison(
        data: "LazySNPAEData",
        config: "ComparisonPlot",
        *args: "Any",
        fig: "Figure | None" = None,
        ax: "Axis | None" = None,
        force: bool = False,
        save: bool = True,
        decorate: bool = True,
        mask: "npt.NDArray[float] | None" = None,
        sn_mask: "npt.NDArray[float] | None" = None,
        spec_mask: "npt.NDArray[float] | None" = None,
        wl_mask: "npt.NDArray[float] | None" = None,
        **kwargs: "Any",
    ) -> tuple["Figure", "Axis"] | tuple[None, None]:
        savepath = (config.savepath or Path()) / f"{config.name}.{config.ext}"
        if savepath.exists() and not force:
            Plotter.close(fig, ax)
            return None, None
        (
            wl,
            amplitude,
            sigma,
            _sn_name,
            _time,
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
        )

        input_mask = np.logical_not(input_mask)
        base_mask = config.base_mask if config.base_mask is not None else input_mask

        x = np.ma.masked_array(wl, input_mask).mean(axis=(0, 1))
        y = np.ma.masked_array(amplitude, input_mask)
        yerr = np.ma.masked_array(sigma, input_mask)
        x_prime = np.ma.masked_array(config.base_wl, base_mask).mean(axis=(0, 1))
        y_prime = np.ma.masked_array(config.base_amp, base_mask)
        yerr_prime = np.ma.masked_array(config.base_sigma, base_mask)

        if fig is None:
            fig = Plotter.figure(fig)
        if ax is None:
            spectra_ax = Plotter.axis(
                fig,
                311,
            )
            residual_ax = Plotter.axis(
                fig,
                312,
                sharex=spectra_ax,
            )
            pull_ax = Plotter.axis(
                fig,
                313,
                sharex=residual_ax,
            )
            spectra_ax.tick_params("x", labelbottom=False, bottom=False)
            residual_ax.tick_params("x", labelbottom=False, bottom=False)
            fig.get_layout_engine().set(wspace=0, hspace=0, w_pad=0 / 72, h_pad=0 / 72)
            ax = [spectra_ax, residual_ax, pull_ax]
        else:
            spectra_ax, residual_ax, pull_ax = ax

        order = np.argsort(x)
        x = x[order]
        y = y[..., order]
        yerr = yerr[..., order]

        # Mean
        scale = (~y.mask).sum(axis=(0, 1))
        y_mean = y.sum(axis=(0, 1)) / scale
        yerr_mean = np.ma.sqrt((yerr * yerr).sum(axis=(0, 1))) / scale
        y_var = ((y - y_mean) ** 2).sum(axis=(0, 1)) / scale
        y_std = np.sqrt(y_var)
        y_sem = np.sqrt(y_var / scale)

        order_prime = np.argsort(x_prime)
        x_prime = x_prime[order_prime]
        y_prime = y_prime[..., order_prime]
        yerr_prime = yerr_prime[..., order_prime]

        # Weighted Mean
        scale_prime = (~y_prime.mask).sum(axis=(0, 1))
        y_prime_mean = y_prime.sum(axis=(0, 1)) / scale_prime
        yerr_prime_mean = (
            np.ma.sqrt((yerr_prime * yerr_prime).sum(axis=(0, 1))) / scale_prime
        )
        y_prime_var = ((y_prime - y_prime_mean) ** 2).sum(axis=(0, 1)) / scale_prime
        y_prime_std = np.sqrt(y_prime_var)
        y_prime_sem = np.sqrt(y_prime_var / scale_prime)

        if config.plot_base:
            fig, spectra_ax, _ebar = Plotter.errorbar(
                x_prime,
                y_prime_mean,
                *args,
                fig=fig,
                ax=spectra_ax,
                yerr=yerr_prime_mean,
                linestyle="-",
                color="black",
                zorder=10,
                **kwargs,
            )
            fig, spectra_ax, _fill = Plotter.fill_between(
                x_prime,
                y_prime_mean - y_prime_sem,
                y_prime_mean + y_prime_sem,
                *args,
                fig=fig,
                ax=spectra_ax,
                facecolor=to_rgba("black", alpha=0.5),
                edgecolor="none",
                zorder=5,
                **kwargs,
            )
            fig, spectra_ax, _fill = Plotter.fill_between(
                x_prime,
                y_prime_mean - y_prime_std,
                y_prime_mean + y_prime_std,
                *args,
                fig=fig,
                ax=spectra_ax,
                facecolor=to_rgba("black", alpha=0.25),
                edgecolor=to_rgba("black", alpha=0.75),
                zorder=1,
                **kwargs,
            )
            base_label = (config.plot_kwargs or {}).get("base_label", "Base")
            if base_label is not None:
                fig, spectra_ax, _lines = Plotter.lines(
                    [],
                    [],
                    *args,
                    fig=fig,
                    ax=spectra_ax,
                    label=f"{base_label}\n(SNRSum={int(SNR(data))})",
                    linestyle="-",
                    color="black",
                    **kwargs,
                )

        fig, spectra_ax, ebar = Plotter.errorbar(
            x,
            y_mean,
            *args,
            fig=fig,
            ax=spectra_ax,
            yerr=yerr_mean,
            linestyle="-",
            zorder=10,
            **kwargs,
        )
        c = ebar.lines[0].get_color()
        fig, spectra_ax, _fill = Plotter.fill_between(
            x,
            y_mean - y_sem,
            y_mean + y_sem,
            *args,
            fig=fig,
            ax=spectra_ax,
            facecolor=to_rgba(c, alpha=0.5),
            edgecolor="none",
            zorder=5,
            **kwargs,
        )
        fig, spectra_ax, _fill = Plotter.fill_between(
            x,
            y_mean - y_std,
            y_mean + y_std,
            *args,
            fig=fig,
            ax=spectra_ax,
            facecolor=to_rgba(c, alpha=0.25),
            edgecolor=to_rgba(c, alpha=0.75),
            zorder=1,
            **kwargs,
        )
        label = (config.plot_kwargs or {}).get("label")
        if label is not None:
            fig, spectra_ax, _lines = Plotter.lines(
                [],
                [],
                *args,
                fig=fig,
                ax=spectra_ax,
                label=f"{label}\n(SNRSum={int(SNR(data))})",
                linestyle="-",
                c=c,
                **kwargs,
            )

        fig, residual_ax, _hline = Plotter.axhline(
            0, color="black", fig=fig, ax=residual_ax
        )

        # Restrict to overlap in x
        x_min = max(x.min(), x_prime.min())
        x_max = min(x.max(), x_prime.max())

        mask_overlap = (x >= x_min - 1) & (x <= x_max + 1)
        mask_overlap_prime = (x_prime >= x_min - 1) & (x_prime <= x_max + 1)

        # Extract overlapping regions
        x_common = x[mask_overlap]
        y_common = y[..., mask_overlap]
        yerr_common = yerr[..., mask_overlap]
        scale_common = (~y_common.mask).sum(axis=(0, 1))
        y_common_mean = y_common.sum(axis=(0, 1)) / scale_common
        yerr_common_mean = (
            np.ma.sqrt((yerr_common * yerr_common).sum(axis=(0, 1))) / scale_common
        )
        y_common_var = ((y_common - y_common_mean) ** 2).sum(axis=(0, 1)) / scale_common
        y_common_std = np.sqrt(y_common_var)
        y_common_sem = np.sqrt(y_common_var / scale_common)

        x_prime_common = x_prime[mask_overlap_prime]
        y_prime_common = y_prime[..., mask_overlap_prime]
        yerr_prime_common = yerr_prime[..., mask_overlap_prime]

        scale_prime_common = (~y_prime_common.mask).sum(axis=(0, 1))
        y_prime_common_mean = y_prime_common.sum(axis=(0, 1)) / scale_prime_common
        yerr_prime_common_mean = (
            np.ma.sqrt((yerr_prime_common * yerr_prime_common).sum(axis=(0, 1)))
            / scale_prime_common
        )
        y_prime_common_var = ((y_prime_common - y_prime_common_mean) ** 2).sum(
            axis=(0, 1)
        ) / scale_prime_common
        y_prime_common_std = np.sqrt(y_prime_common_var)
        y_prime_common_sem = np.sqrt(y_prime_common_var / scale_prime_common)

        # The data and base wavelength grids can differ (different binning or
        # wavelength masks), so put the base means on the data's grid.
        if x_prime_common.shape != x_common.shape or not np.allclose(
            np.ma.filled(x_prime_common, np.nan), np.ma.filled(x_common, np.nan)
        ):

            def _to_common(
                v: "np.ma.MaskedArray",
            ) -> "np.ma.MaskedArray":
                xp = np.ma.filled(x_prime_common, np.nan)
                good = np.isfinite(xp) & ~np.ma.getmaskarray(v)
                xc = np.ma.filled(x_common, np.nan)
                if good.sum() < 2:
                    return np.ma.masked_all(xc.shape)
                out = np.interp(xc, xp[good], np.asarray(v)[good])
                outside = (xc < xp[good].min()) | (xc > xp[good].max())
                return np.ma.masked_array(out, mask=outside | ~np.isfinite(xc))

            y_prime_common_mean = _to_common(y_prime_common_mean)
            yerr_prime_common_mean = _to_common(yerr_prime_common_mean)

        # Residual with masks respected
        y_residual_mean = y_common_mean - y_prime_common_mean
        yerr_residual_mean = np.sqrt(
            yerr_common_mean * yerr_common_mean
            + yerr_prime_common_mean * yerr_prime_common_mean
        )

        fig, residual_ax, ebar = Plotter.errorbar(
            x_common,
            y_residual_mean,
            yerr=yerr_residual_mean,
            *args,
            fig=fig,
            ax=residual_ax,
            linestyle="-",
            **kwargs,
        )

        symlog_max = 10
        symlog_scale = 2
        if (
            np.abs(y_residual_mean + yerr_residual_mean).max() > symlog_max
            or np.abs(y_residual_mean - yerr_residual_mean).max() > symlog_max
        ):
            residual_ax.set_yscale(
                "symlog", linthresh=symlog_max, linscale=symlog_scale
            )

        fig, pull_ax, _hline = Plotter.axhline(1, color="black", fig=fig, ax=pull_ax)

        y_pull_mean = np.abs(y_residual_mean) / yerr_residual_mean

        fig, pull_ax, ebar = Plotter.errorbar(
            x_common,
            y_pull_mean,
            *args,
            fig=fig,
            ax=pull_ax,
            linestyle="-",
            **kwargs,
        )

        symlog_max = 10
        symlog_scale = 2
        if y_pull_mean.max() > symlog_max:
            pull_ax.set_yscale("symlog", linthresh=symlog_max, linscale=symlog_scale)

        symlog_max = 10
        symlog_scale = 2
        if (
            np.abs(y_mean + yerr_mean).max() > symlog_max
            or np.abs(y_mean - yerr_mean).max() > symlog_max
            or np.abs(y_mean + y_std).max() > symlog_max
            or np.abs(y_mean - y_std).max() > symlog_max
            or np.abs(y_prime_mean + yerr_prime_mean).max() > symlog_max
            or np.abs(y_prime_mean - yerr_prime_mean).max() > symlog_max
            or np.abs(y_prime_mean + y_prime_std).max() > symlog_max
            or np.abs(y_prime_mean - y_prime_std).max() > symlog_max
        ):
            spectra_ax.set_yscale("symlog", linthresh=symlog_max, linscale=symlog_scale)

        fig.align_ylabels(ax)

        if decorate:
            spectra_ax.set_ylabel("Amplitude")
            residual_ax.set_ylabel("Residual")
            pull_ax.set_xlabel("Wavelength [Å]")
            pull_ax.set_ylabel("Abs Pull")
            spectra_ax.set_title(
                (config.plot_kwargs or {}).get("title", config.name.capitalize())
            )
            leg = spectra_ax.legend(bbox_to_anchor=(1.0, 1.0))
            leg.set_in_layout(False)
            # Trigger a draw so that constrained layout is executed once
            # before we turn it off when printing....
            fig.canvas.draw()
            # We want the legend included in the bbox_inches='tight' calcs.
            leg.set_in_layout(True)
            # We don't want the layout to change at this point.
            fig.set_layout_engine("none")

        if save:
            fig = Plotter.save(fig, savepath)
            Plotter.close(fig, ax)
            return None, None
        return fig, ax
