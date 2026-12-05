"""Seeded synthetic raw inputs in the data step's on-disk format.

8 SNe (6 train, 2 test), 3-14 spectra each in phase [-9, 35], 48 log-spaced pixels.
No survey data enters the repository: everything here is generated from `SEED`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 20261204
N_SN = 8
N_TEST = 2
N_WL = 48
# Spectra per SN, varied so that spectral masking hits SNe with few and many spectra
N_SPEC = [14, 11, 6, 4, 12, 3, 5, 9]
WL = np.logspace(np.log10(3300.0), np.log10(8600.0), N_WL)


def write_raw_inputs(root: Path, sigma_scale: float = 1.0) -> dict[str, Any]:
    """Write meta/idr/mask/colourlaw/splits/spectra files under `root`.

    `sigma_scale` multiplies the written sigma (sensitivity experiments only).
    """
    rng = np.random.default_rng(SEED)
    spec_dir = root / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)

    names = [f"SYN{i:02d}" for i in range(N_SN)]
    rows, idr = [], []
    for i, sn in enumerate(names):
        z = 0.03 + 0.01 * i
        x1, c = rng.normal(0, 1), rng.normal(0, 0.1)
        x0 = 2e-3 * (1 + 0.1 * rng.normal())
        # SN-level columns must be identical on every row of a SN (the data step
        # de-duplicates SN rows on them)
        mb, hubble_resid = -19.3 + 0.1 * rng.normal(), 0.1 * rng.normal()
        n_spec = N_SPEC[i]
        phases = np.sort(rng.uniform(-9, 35, n_spec))
        idr.append(f"{sn} {53500.0 + 7 * i:.2f} {rng.uniform(0.2, 0.8):.2f}")
        for k, phase in enumerate(phases):
            sid = f"{sn}_{k:02d}"
            shape = np.exp(-0.5 * ((WL - 5500.0) / (1500.0 + 20 * phase)) ** 2)
            ripple = 1 + 0.15 * np.sin(WL / 350.0 + 0.1 * phase + x1)
            flux = 1.5 * (1 + 0.1 * c) * shape * ripple * (1 - 0.01 * abs(phase - 2))
            flux = np.clip(flux, 0.02, None)
            sigma = 0.02 * flux + 0.005 + 0.002 * rng.random(N_WL)
            flux = flux + sigma * rng.normal(size=N_WL)
            path = spec_dir / f"{sid}.txt"
            pd.DataFrame(
                {"wave": WL, "flux": flux, "sigma": sigma * sigma_scale}
            ).to_csv(path, index=False)
            rows.append(
                {
                    "id": sid,
                    "sn": sn,
                    "phase": float(phase),
                    "z": z,
                    "MB": mb,
                    "x0": x0,
                    "x1": x1,
                    "c": c,
                    "path": str(path),
                    "hubble_resid": hubble_resid,
                }
            )
    pd.DataFrame(rows).to_csv(root / "meta.csv", index=False)
    (root / "IDR.txt").write_text("\n".join(idr) + "\n")
    # One (unused) entry so the whitespace-separated mask file is non-empty
    (root / "mask.txt").write_text("NOSUCH 00_000_000_000 1 3298.68 9701.23\n")
    np.savetxt(
        root / "colourlaw.txt",
        np.column_stack([WL, 1.7 - 0.5 * (WL - 3300.0) / 5300.0]),
    )
    train, test = names[:-N_TEST], names[-N_TEST:]
    (root / "split.toml").write_text(
        f"[0]\ntrain = {train!r}\ntest = {test!r}\nvalidate = []\n".replace("'", '"')
    )
    return {"names": names, "train": train, "test": test}


def data_config(root: Path, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "Data",
        "data_dir": str(root),
        "meta": "meta.csv",
        "idr": "IDR.txt",
        "mask": "mask.txt",
        "data_splits": "split.toml",
        "n_kfolds": 1,
        # `-1` means `n_spectra = sn_dim` in the data step, which would cap each SN at
        # 8 spectra here (8 SNe); real runs have far more SNe than spectra per SN
        "n_spectra": 100,
        "colourlaw": "colourlaw.txt",
        "min_phase": -10,
        "max_phase": 40,
        "min_wavelength": 3298.68,
        "max_wavelength": 9701.23,
        "analysis": {"skip": True},
    }
    base.update(overrides)
    return {"data": {"name": "DataStep", "base": base}}


def pae_config(epochs: int = 10, **overrides: Any) -> dict[str, Any]:
    """A PAE step trained from scratch on the synthetic data (defaults otherwise)."""
    base: dict[str, Any] = {
        "name": "PAE",
        "data": "Data",
        "backend": "tf",
        "physical_latents": True,
        "seperate_latent_training": True,
        "seperate_z_latent_training": False,
        "validation_frac": 0,
        "n_batches": 1,
        "activation": "relu",
        "scheduler": "ExponentialDecay",
        "optimiser": "AdamW",
        "loss": "WHuber",
        "debug": False,
        "profile": False,
        "min_redshift": 0.02,
        "max_redshift": 1.0,
        "kernel_regulariser": "L2",
        "kernel_regulariser_penalty": 100,
        "delta_av_epochs": epochs,
        "zs_epochs": epochs,
        "delta_m_epochs": epochs,
        "delta_p_epochs": epochs,
        "final_epochs": epochs,
        "analysis": {"skip": True},
    }
    # Absolute decay steps: the default fractions of the epochs round to 0 for tiny runs
    for stage in ("delta_av", "zs", "delta_m", "delta_p", "final"):
        base[f"{stage}_lr_decay_steps"] = epochs
    base.update(overrides)
    return {"pae": {"name": "PAEStep", "base": base}}


def nflow_config(epochs: int = 20, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "NFlow",
        "data": "Data",
        "pae": "PAE",
        "backend": "tf",
        "physical_latents": True,
        "n_layers": 2,
        "n_hidden_units": 8,
        "validation_frac": 0,
        "n_batches": 1,
        "repeats": 1,
        "activation": "relu",
        "optimiser": "Adam",
        "debug": False,
        "profile": False,
        "epochs": epochs,
        "analysis": {"skip": True},
    }
    base.update(overrides)
    return {"nflow": {"name": "NFlowStep", "base": base}}


def sim_config(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "SimData",
        "data": "Data",
        "pae": "PAE",
        "nflow": "NFlow",
        "n_sn": 4,
        # Rest frame (no `redshift`): 50 days / 5 = 10 epochs, within the PAE's spec_dim (14).
        # A redshift of 1.2 would give 23 epochs and overflow it
        "cadence": 5,
        "analysis": {"skip": True},
    }
    base.update(overrides)
    return {"sim": {"name": "SimStep", "base": base}}


def posterior_config(**overrides: Any) -> dict[str, Any]:
    """A short MAP + HMC fit on the real (synthetic) test SNe and on the simulated SNe."""
    base: dict[str, Any] = {
        "name": "Posterior",
        "data": "Data",
        "pae": "PAE",
        "nflow": "NFlow",
        "backend": "tf",
        "iterations": 1,
        "train_delta_m": True,
        "train_delta_p": True,
        "train_bias": False,
        "validation_frac": 0,
        "tolerance": 1e-2,
        "x_tolerance": 1e-2,
        "n_random_chains": 1,
        "n_delta_m_chains": 1,
        "n_delta_av_chains": 1,
        "n_walkers": 2,
        "n_leapfrog_adaption": 3,
        "n_leapfrog_burnin": 3,
        "n_leapfrog_run": 3,
        "n_adaption_steps": 6,
        "n_burnin_steps": 3,
        "n_run_steps": 8,
        "target_acceptance_rate": 0.85,
        "covariance_window": 0.4,
        "init_dispersion": 1.0,
        "debug": False,
        "profile": False,
        "train_subset": False,
        "analysis": {"skip": True},
    }
    base.update(overrides)
    sim = {
        "external": False,
        "name": "SimPosterior",
        "data": "SimData",
        "train_subset": True,
        "test_subset": False,
    }
    return {"posterior": {"name": "PosteriorStep", "base": base, "variant": [sim]}}
