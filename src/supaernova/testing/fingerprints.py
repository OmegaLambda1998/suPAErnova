"""Per-stage fingerprint extractors.

Each function takes a built/loaded step (or a results file) and returns a nested dict of
scalars and arrays; `golden.flatten` turns it into the flat form stored as a golden.
They only call public or documented internals of the steps, on CPU, with fixed seeds,
and never mutate the step's results.

Shared by `suPAErnova/tests` (synthetic data) and `suPAErnova_redux/tests` (real data,
frozen checkpoints).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .golden import summarise

# Terms of the PAE loss, as named in `TFPAEModel.compute_loss`. `loss_cov_excess` is logged
# only (not part of the optimised total).
LOSS_TERMS = (
    "loss",
    "loss_pred",
    "loss_model",
    "loss_resid",
    "loss_delta",
    "loss_cov",
    "loss_cov_excess",
)
# Terms that are part of the optimised total (the gradient of each is fingerprinted)
GRAD_TERMS = tuple(t for t in LOSS_TERMS if t != "loss_cov_excess")


# --- Config ---------------------------------------------------------------------------
def config_fingerprint(options: Any) -> dict[str, Any]:
    """Resolved pydantic options of a step, defaults included, minus machine paths.

    Catches changed defaults (e.g. of `mask_fraction`).
    """
    # Field by field: the options also carry non-config objects (a Logger, the path config)
    skip = {"log", "paths", "config", "analysis", "callbacks"}
    dump: dict[str, Any] = {}
    for field in type(options).model_fields:
        if field in skip:
            continue
        try:
            dump[field] = options.model_dump(mode="json", include={field})[field]
        except Exception:  # noqa: BLE001
            dump[field] = "<unserialisable>"

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: clean(v)
                for k, v in value.items()
                if k not in ("paths", "config", "log", "name", "id")
            }
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str) and value.startswith("/"):
            return "<path>"
        return value

    flat: dict[str, Any] = {}

    def walk(value: Any, prefix: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{prefix}.{k}" if prefix else k)
        elif isinstance(value, list):
            flat[prefix] = repr(value)
        else:
            flat[prefix] = value

    walk(clean(dump), "")
    return flat


# --- Data -----------------------------------------------------------------------------
def data_fingerprint(npz_path: Path) -> dict[str, Any]:
    """Hash, shape and moments of every array in a step's `data.npz`, plus mask stats."""
    d = np.load(npz_path, allow_pickle=True)
    out: dict[str, Any] = {key: summarise(d[key]) for key in d.files}
    if {"sigma", "mask", "amplitude"} <= set(d.files):
        mask = d["mask"].astype(bool)
        sigma = d["sigma"][mask]
        amp = d["amplitude"][mask]
        out["masked"] = {
            "n_unmasked_pixels": int(mask.sum()),
            "sigma_median": float(np.median(sigma)) if sigma.size else None,
            "sigma_min": float(sigma.min()) if sigma.size else None,
            "sigma_max": float(sigma.max()) if sigma.size else None,
            "amp_median": float(np.median(amp)) if amp.size else None,
            "snr_median": float(np.median(amp / sigma)) if sigma.size else None,
        }
    if "spec_mask" in d.files and "sn_mask" in d.files:
        n_spec = d["spec_mask"].astype(bool).sum(axis=(1, 2))
        out["n_spectra_per_sn"] = summarise(n_spec)
        out["n_sn"] = int(d["sn_mask"].shape[0])
    # Only with filters (the last throughput axis is [filters..., spectrum]): a spectra-only
    # file gets no extra keys, so goldens recorded before photometry was covered still match
    if "throughput" in d.files and d["throughput"].shape[-1] > 1:
        out["phot"] = _phot_fingerprint(d)
    return out


def _phot_fingerprint(d: Any) -> dict[str, Any]:
    """Photometric points per filter, their amplitude/sigma, and rows per SN."""
    n_filters = d["throughput"].shape[-1] - 1
    # `spec_mask` flags rows that hold an observation; `spectra_mask` / `phot_mask` split those
    # into spectra and photometry
    phot = d["phot_mask"].astype(bool)  # (sn, spec, 1)
    # `spectra_mask` alone is also true for empty padding slots in real-photometry data
    # (`~is_phot`), so spectrum rows are those that exist as well
    spec = d["spectra_mask"].astype(bool) & d["spec_mask"].astype(bool)
    # The effective wavelength is one-hot over filters, so the band of a row is its argmax
    band = np.argmax(d["effective_wavelength"] > 0, axis=-1)  # (sn, spec, wl)
    on_band = (d["effective_wavelength"] > 0).any(axis=-1)
    point = (
        phot & on_band & d["mask"].astype(bool)
    )  # photometric pixels, (sn, spec, wl)
    out: dict[str, Any] = {
        "n_filters": n_filters,
        "n_phot_rows": int(phot.sum()),
        "n_spec_rows": int(spec.sum()),
        "n_points": int(point.sum()),
        "phot_per_sn": summarise(phot.sum(axis=(1, 2))),
        "spec_per_sn": summarise(spec.sum(axis=(1, 2))),
        "n_sn_phot_only": int(
            ((phot.sum(axis=(1, 2)) > 0) & (spec.sum(axis=(1, 2)) == 0)).sum()
        ),
        "per_filter": {
            f"f{i}": int((point & (band == i)).sum()) for i in range(n_filters + 1)
        },
    }
    if point.any():
        out["amp_median"] = float(np.median(d["amplitude"][point]))
        out["sigma_median"] = float(np.median(d["sigma"][point]))
    return out


# --- PAE ------------------------------------------------------------------------------
def _subset_inputs(step: Any, prefix: str) -> dict[str, Any]:
    """The arrays the PAE model is called with for one subset (see `PAE._result`)."""
    data = getattr(step, f"{prefix}data")
    inp = {
        "phase": data.time.astype(np.float32),
        "dphase": data.dphase,
        "amplitude": data.amplitude.astype(np.float32),
        "sigma": data.sigma.astype(np.float32),
        "wavelength": data.wavelength,
        "throughput": data.throughput,
        "effective_wavelength": data.effective_wavelength,
        "spectra_mask": data.spectra_mask,
        "phot_mask": data.phot_mask,
        "mask": getattr(step, f"{prefix}mask").astype(bool),
        "sn_mask": getattr(step, f"{prefix}sn_mask").astype(bool),
        "spec_mask": getattr(step, f"{prefix}spec_mask").astype(bool),
        "wl_mask": getattr(step, f"{prefix}wl_mask").astype(bool),
    }
    data.clear()
    return inp


def _forward(model: Any, inp: dict[str, Any]) -> tuple[Any, Any]:
    latents, pred = model(
        (inp["phase"], inp["amplitude"]),
        mask=inp["mask"],
        sn_mask=inp["sn_mask"],
        spec_mask=inp["spec_mask"],
        wl_mask=inp["wl_mask"],
        wavelength=inp["wavelength"],
        sigma=inp["sigma"],
        throughput=inp["throughput"],
        effective_wavelength=inp["effective_wavelength"],
        spectra_mask=inp["spectra_mask"],
        phot_mask=inp["phot_mask"],
    )
    model.compute_loss(
        latents,
        inp["amplitude"],
        pred,
        sample_weight=inp["sigma"],
        mask=inp["mask"],
        sn_mask=inp["sn_mask"],
        spec_mask=inp["spec_mask"],
        wl_mask=inp["wl_mask"],
    )
    return latents, pred


def _scalar(x: Any) -> float:
    return float(np.asarray(x))


def _prepped(model: Any, packed: tuple[Any, ...], seed: int) -> tuple[Any, ...]:
    model.set_seed(seed)
    return model.prep_data_per_epoch((packed,))


def grad_fingerprint(
    model: Any, packed: tuple[Any, ...], *, seed: int = 0
) -> dict[str, float]:
    """Gradient norm of each loss term, on the data the optimiser sees in an epoch.

    That is the training-style packed arrays (masked entries = -HUGE) after augmentation
    with `seed`, with `training=True`. Evaluating on the zero-filled arrays used for
    inference gives NaN gradients at padded pixels, which says nothing about training.
    The ratio of these norms is the effective relative weight of the loss terms.
    """
    from supaernova._tf import tf

    (
        phase,
        amplitude,
        d_amp,
        mask,
        sn_mask,
        spec_mask,
        wl_mask,
        wavelength,
        sigma,
        throughput,
        effective_wavelength,
        spectra_mask,
        phot_mask,
    ) = _prepped(model, packed, seed)
    with tf.GradientTape(persistent=True) as tape:
        latents, pred = model(
            tf.concat((phase, amplitude), axis=-1),
            mask=mask,
            sn_mask=sn_mask,
            spec_mask=spec_mask,
            wl_mask=wl_mask,
            wavelength=wavelength,
            sigma=sigma,
            throughput=throughput,
            effective_wavelength=effective_wavelength,
            spectra_mask=spectra_mask,
            phot_mask=phot_mask,
            training=True,
        )
        model.compute_loss(
            x=latents,
            y=amplitude,
            y_pred=pred,
            sample_weight=d_amp,
            mask=mask,
            sn_mask=sn_mask,
            spec_mask=spec_mask,
            wl_mask=wl_mask,
            training=True,
        )
        terms = {
            t: tf.convert_to_tensor(model.get_loss(t), dtype=tf.float32)
            for t in GRAD_TERMS
        }
    out: dict[str, float] = {}
    for name, value in terms.items():
        grads = tape.gradient(value, model.trainable_variables)
        sq = sum(float(tf.reduce_sum(g * g)) for g in grads if g is not None)
        out[name] = sq**0.5
    del tape
    return out


def _packed_train_data(inp: dict[str, Any]) -> tuple[Any, ...]:
    """The 14-tuple `train_model` hands to `prep_data_per_epoch` (masked entries = -HUGE)."""
    from supaernova._tf import HUGE, tf

    def where(mask: Any, x: Any) -> Any:
        x = tf.convert_to_tensor(x)
        return tf.cast(tf.where(mask, x, -HUGE * tf.ones_like(x)), tf.float32)

    return (
        where(inp["spec_mask"], inp["phase"]),
        where(inp["spec_mask"], inp["dphase"]),
        where(inp["mask"], inp["amplitude"]),
        where(inp["mask"], inp["sigma"]),
        inp["mask"],
        inp["sn_mask"],
        inp["spec_mask"],
        inp["wl_mask"],
        inp["wavelength"],
        inp["sigma"],
        inp["throughput"],
        inp["effective_wavelength"],
        inp["spectra_mask"],
        inp["phot_mask"],
    )


def augmentation_fingerprint(
    model: Any,
    inp: dict[str, Any],
    seeds: tuple[int, ...] = (0, 1, 2),
    mask_fractions: tuple[float | None, ...] = (None, 0.5),
) -> dict[str, Any]:
    """Realised data augmentation (spectral dropout, phase and amplitude shifts).

    A change to how `mask_fraction` is applied silently changes how hard the PAE trains,
    so the realised dropout is recorded, not just the option. `None` is the configured
    `mask_fraction`; the others override it, so that the slot rule is exercised at
    several dropout levels.
    """
    packed = _packed_train_data(inp)
    phase0, amp0, mask0, spec_mask = packed[0], packed[2], packed[4], packed[6]
    configured = model.mask_fraction
    out: dict[str, Any] = {}
    try:
        for frac in mask_fractions:
            model.mask_fraction = configured if frac is None else frac
            label = "cfg" if frac is None else f"frac{frac:g}"
            for k in seeds:
                (phase1, amp1, _, mask1, *_rest) = _prepped(model, packed, k)
                real = np.asarray(mask0).any(axis=-1)  # (sn, spec)
                kept = np.asarray(mask1).any(axis=-1)
                n_real = real.sum(axis=1)
                n_drop = n_real - kept.sum(axis=1)
                has = n_real > 0
                dropped = np.where(has, n_drop / np.maximum(n_real, 1), np.nan)
                sm = np.asarray(spec_mask).astype(bool)
                m0 = np.asarray(mask0).astype(bool)
                dphase = (np.asarray(phase1) - np.asarray(phase0))[sm]
                damp = (np.asarray(amp1) - np.asarray(amp0))[m0]
                out[f"{label}_seed{k}"] = {
                    "drop_frac_mean": float(np.nanmean(dropped)),
                    "drop_frac_min": float(np.nanmin(dropped)),
                    "drop_frac_max": float(np.nanmax(dropped)),
                    "drop_total": int(n_drop.sum()),
                    "drop_sn_none": float(np.mean(n_drop[has] == 0)),
                    "drop_frac_spectra": float(n_drop.sum() / max(n_real.sum(), 1)),
                    "aug_phase_mean": float(dphase.mean()),
                    "aug_phase_std": float(dphase.std()),
                    "aug_amp_mean": float(damp.mean()),
                    "aug_amp_std": float(damp.std()),
                }
    finally:
        model.mask_fraction = configured
    return out


def pae_fingerprint(
    step: Any,
    *,
    subsets: tuple[str, ...] = ("train", "test"),
    aug_seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Loss terms, covariance pair counts, latent statistics and gradient norms of a trained
    PAE, at every stage checkpoint, with no augmentation (plus the realised augmentation).

    `step` is the inner PAE step (`run.pae_step.variants[name]`) after its results have been
    gathered (`run.pae_step.results[name]`), so its data, masks and `run_stages` exist.
    """
    out: dict[str, Any] = {"config": config_fingerprint(step.options)}
    inputs = {s: _subset_inputs(step, f"{s}_") for s in subsets}

    last_model = None
    for stage in step.run_stages:
        model = step.model.__class__(step)
        savepath = step.paths.results / step.model_name / f"{stage.stage}_{stage.fname}"
        stage.prev_stage = None
        model.stage = stage
        model.load_checkpoint(savepath, reset_weights=False)
        last_model = model

        res: dict[str, Any] = {}
        rank = np.asarray(model.encoder.latent_rank)
        n_lat = int(rank.size)
        n_active = int((rank < float(model.encoder.stage_num)).sum())
        res["n_latents"] = n_lat
        res["n_active_latents"] = n_active
        # Every off-diagonal pair is penalised
        res["pairs_all"] = n_lat * (n_lat - 1)
        res["pairs_active"] = n_active * (n_active - 1)

        for s, inp in inputs.items():
            latents, _ = _forward(model, inp)
            sub: dict[str, Any] = {t: _scalar(model.get_loss(t)) for t in LOSS_TERMS}
            lat = np.asarray(latents)[:, 0, :]
            kept = inp["sn_mask"][:, 0, 0]
            sub["latent_mean"] = lat[kept].mean(axis=0)
            sub["latent_std"] = lat[kept].std(axis=0)
            if kept.sum() > 2:
                with np.errstate(invalid="ignore", divide="ignore"):
                    corr = np.corrcoef(lat[kept].T)
                corr = np.nan_to_num(corr)
                sub["latent_corr"] = corr
                sub["sum_r2_offdiag"] = float(np.sum(corr**2) - np.trace(corr**2))
            res[s] = sub

        train = inputs.get("train")
        if train is not None:
            res["grad_norm"] = grad_fingerprint(model, _packed_train_data(train))
        out[f"stage{stage.stage}"] = res

    if last_model is not None and "train" in inputs:
        out["aug"] = augmentation_fingerprint(last_model, inputs["train"], aug_seeds)
    return out


# --- NFlow ----------------------------------------------------------------------------
def nflow_fingerprint(
    step: Any, results: Any, *, subsets: tuple[str, ...] = ("train", "test")
) -> dict[str, Any]:
    """Flow statistics on the PAE latents: NLL, u-space moments, round-trip error.

    `step` is the inner NFlow step and `results` its gathered results
    (`run.nflow_step.results[name]`). `log_prob` in the results is the negated model output,
    i.e. the per-SN NLL *including* the covariance penalty; the pure flow log-prob is
    recorded separately, so a change to either shows up on its own.
    """
    from scipy.stats import skew

    out: dict[str, Any] = {"config": config_fingerprint(step.options)}
    # The model `_result` called (and so built); `step.model` is not guaranteed to be it
    model = results.model
    for s in subsets:
        res = results.models[s]
        kept = np.asarray(getattr(model, f"{s}_mask"))[:, 0].astype(bool).reshape(-1)
        z = np.asarray(res.z_latents)[kept]
        u = np.asarray(res.u_latents)[kept]
        round_trip = np.asarray(res.u_to_z_latents)[kept]
        # The model output is already restricted to the SNe in the mask (the latents are not)
        nll = np.asarray(res.log_prob).reshape(-1)
        flow_lp = np.asarray(model.flow.log_prob(np.asarray(res.z_latents, np.float32)))
        flow_lp = flow_lp.reshape(-1)[kept]
        assert nll.shape == flow_lp.shape, (nll.shape, flow_lp.shape)
        sub: dict[str, Any] = {
            "n_sn": int(kept.sum()),
            "nll": nll,
            "nll_mean": float(nll.mean()),
            "flow_log_prob": flow_lp,
            "flow_log_prob_mean": float(flow_lp.mean()),
            # NLL minus the pure-flow NLL is the covariance penalty term
            "cov_penalty_mean": float((nll + flow_lp).mean()),
            "z_mean": z.mean(axis=0),
            "z_std": z.std(axis=0),
            "u_mean": u.mean(axis=0),
            "u_std": u.std(axis=0),
            "u_skew": skew(u, axis=0),
            "round_trip_max_abs": float(np.abs(round_trip - z).max()),
        }
        out[s] = sub
    return out


# --- Sim ------------------------------------------------------------------------------
def sim_fingerprint(step: Any, results_dir: Path) -> dict[str, Any]:
    """Hash and moments of the simulated `data.npz` and `truth.npz`.

    `results_dir` is the step's results folder (it holds `data.npz` and `truth.npz`).
    """
    out: dict[str, Any] = {
        "config": config_fingerprint(step.options),
        "data": data_fingerprint(results_dir / "data.npz"),
    }
    truth = np.load(results_dir / "truth.npz", allow_pickle=True)
    out["truth"] = {key: summarise(truth[key]) for key in truth.files}
    return out


# --- Posterior ------------------------------------------------------------------------
def _model_arrays(result: Any) -> dict[str, Any]:
    """Every array field of a pydantic result (the MAP or HMC result of a posterior)."""
    return {
        field: np.asarray(getattr(result, field))
        for field in type(result).model_fields
        if field != "name" and getattr(result, field) is not None
    }


def posterior_fingerprint(
    step: Any, results: dict[str, Any], *, draw_scale: float = 0.3
) -> dict[str, Any]:
    """MAP and HMC outputs, plus the HMC target evaluated at fixed positions.

    `step` is the inner Posterior step and `results` its gathered results
    (`run.posterior_step.results[name]`, a ``{subset: {seed: result}}`` dict).

    The MAP and HMC outputs depend on the optimiser and sampler as well as on the model, so
    the target is also evaluated directly, at a zero and at a seeded random position:
    those values (log-prior, log-likelihood, log-prob, and the sampler's target with its
    Jacobian) change only if the likelihood, prior or decoder do. The Laplace precision and
    the HMC initial position and step sizes are recorded because a change to how step
    sizes are set shows up as mixing, not as a different posterior mean.
    """
    from supaernova._tf import tf

    out: dict[str, Any] = {"config": config_fingerprint(step.options)}
    for subset, by_seed in results.items():
        for seed, result in by_seed.items():
            key = f"{subset}_{seed}"
            model = step.model.__class__(step, subset, int(seed))
            model.load_checkpoint(
                step.paths.results / model.name / subset / str(seed),
                load_map=True,
                load_hmc=True,
            )
            n_sn, n_par = (int(d) for d in model.hmc.samples.shape[-2:])
            rng = np.random.default_rng(0)
            fixed = {
                "zeros": np.zeros((1, n_sn, n_par), np.float32),
                "draw": (draw_scale * rng.normal(size=(1, n_sn, n_par))).astype(
                    np.float32
                ),
            }
            target: dict[str, Any] = {}
            for label, pos in fixed.items():
                x = tf.constant(pos)
                log_prior, log_like, log_prob = model.unnormalized_posterior_log_prob(
                    x, additional_outputs=True
                )
                target[label] = {
                    "log_prior": np.asarray(log_prior)[0],
                    "log_like": np.asarray(log_like)[0],
                    "log_prob": np.asarray(log_prob)[0],
                    "sampler_target": np.asarray(
                        model.unnormalized_posterior_log_prob(x)
                    )[0],
                }
            precision = np.asarray(
                model._laplace_precision(tf.constant(fixed["zeros"]))
            )
            start, step_size = model._hmc_initial_position()
            out[key] = {
                "map": _model_arrays(result.map),
                "hmc": _model_arrays(result.hmc),
                "target": target,
                "laplace_diag": np.diagonal(precision, axis1=-2, axis2=-1),
                "hmc_start": np.asarray(start),
                "hmc_step_size": np.asarray(step_size),
            }
    return out
