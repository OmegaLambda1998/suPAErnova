# Copyright 2025 Patrick Armstrong
"""Write and read model files.

A model file is a single `.npz`, read with `allow_pickle=False`: a JSON `meta` entry,
the PAE and NFlow weights, and the training statistics Sim and Posterior need. It holds
no per-SN data.
"""

import json
from importlib.metadata import version
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .artefacts import BOUNDS, SUBSETS, FileArtefacts

if TYPE_CHECKING:
    from collections.abc import Callable
    from logging import Logger
    from pathlib import Path

    from numpy import typing as npt

    from supaernova.configs.globals import GlobalConfig
    from supaernova.configs.steps.data import DataStepResult
    from supaernova.steps.pae import PAE

    from .artefacts import LiveArtefacts

    type Slot = tuple[Callable[[], list[Any]], Callable[[list[Any]], Any]]

FORMAT_VERSION = 1

# PAE options which describe the run rather than the model
_RUN_OPTIONS = {
    "name",
    "config",
    "paths",
    "log",
    "extends",
    "external",
    "callbacks",
    "analysis",
    "skip",
    "data",
}
# Only used in training, so a custom function (which can't be stored) is replaced
_TRAINING_DEFAULTS = {
    "scheduler": "ExponentialDecay",
    "optimiser": "AdamW",
    "loss": "WHuber",
    "kernel_regulariser": None,
}


def _portable_activation(activation: Any) -> str:
    from supaernova._tf import tf

    if not (isinstance(activation, str) and hasattr(tf.nn, activation)):
        msg = (
            "Only activation functions named in `tf.nn` can be stored in a model "
            f"file, not {activation!r}"
        )
        raise ValueError(msg)
    return activation


def _pae_options(options: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in type(options).model_fields:
        if key in _RUN_OPTIONS:
            continue
        value = getattr(options, key)
        if key in _TRAINING_DEFAULTS and not isinstance(value, str | None):
            value = _TRAINING_DEFAULTS[key]
        try:
            json.dumps(value)
        except TypeError:
            continue
        out[key] = value
    out["activation"] = _portable_activation(options.activation)
    return out


# --- Weights --------------------------------------------------------------------------
def _variable(var: Any) -> "Slot":
    return (lambda: [var.numpy()]), (lambda values: var.assign(values[0]))


def _layer(layer: Any) -> "Slot":
    return layer.get_weights, layer.set_weights


def _pae_slots(pae: Any) -> "list[Slot]":
    encoder, decoder = pae.encoder, pae.decoder
    return [
        _variable(encoder.moving_means),
        _variable(encoder.stage_num),
        _variable(encoder.latents_physical_mask),
        *(
            _layer(layer)
            for layer in (
                *encoder.encode_layers,
                *encoder.batch_normalisation_layers,
                encoder.encode_spec_layer,
                encoder.encode_output_layer,
                decoder.decode_spec_layer,
                *decoder.decode_layers,
                *decoder.batch_normalisation_layers,
                decoder.decode_output_layer,
                decoder.colourlaw_layer,
            )
        ),
    ]


def _flow_slots(nflow: Any) -> "list[Slot]":
    from supaernova._tf import tfb

    slots: list[Slot] = []
    for bijector in nflow.flow.bijector.bijectors:
        if isinstance(bijector, tfb.Shift):
            slots.append(_variable(bijector.shift))
        elif isinstance(bijector, tfb.Scale):
            slots.append(_variable(bijector.scale))
        elif isinstance(bijector, tfb.Blockwise):
            sas = bijector.bijectors[0]
            slots.append(_variable(sas.skewness.pretransformed_input))
            slots.append(_variable(sas.tailweight.pretransformed_input))
        elif isinstance(bijector, tfb.MaskedAutoregressiveFlow):
            slots.append(_layer(bijector._shift_and_log_scale_fn))
        elif isinstance(bijector, tfb.BatchNormalization):
            slots.append(_layer(bijector.batchnorm))
        elif not isinstance(bijector, tfb.Permute):
            msg = f"Don't know how to store the flow bijector {bijector.name}"
            raise TypeError(msg)
    return slots


def _get_weights(prefix: str, slots: "list[Slot]") -> "dict[str, npt.NDArray[Any]]":
    values = [value for get, _ in slots for value in get()]
    return {f"{prefix}/{i}": np.asarray(value) for i, value in enumerate(values)}


def _set_weights(
    prefix: str, slots: "list[Slot]", arrays: "dict[str, npt.NDArray[Any]]"
) -> None:
    n_stored = sum(key.startswith(f"{prefix}/") for key in arrays)
    i = 0
    for get, assign in slots:
        current = [np.asarray(value) for value in get()]
        stored = [arrays.get(f"{prefix}/{i + j}") for j in range(len(current))]
        for old, new in zip(current, stored, strict=True):
            if new is None or new.shape != old.shape:
                msg = (
                    f"Model file doesn't match the {prefix} architecture: expected "
                    f"shape {old.shape}, got {None if new is None else new.shape}"
                )
                raise ValueError(msg)
        assign(stored)
        i += len(current)
    if i != n_stored:
        msg = f"Model file has {n_stored} {prefix} weights, but the model has {i}"
        raise ValueError(msg)


# --- Models ---------------------------------------------------------------------------
def _build_pae(
    meta: dict[str, Any], *, name: str, log: "Logger", config: "GlobalConfig"
) -> Any:
    from supaernova._tf import tf
    from supaernova.configs.steps.pae.tf import TFPAEConfig
    from supaernova.steps.pae.tf import TFPAEModel

    spec_dim, wl_dim = meta["spec_dim"], meta["wl_dim"]
    # What `TFPAEModel` reads from a PAE step, without any training data
    step = SimpleNamespace(
        name=name,
        log=log,
        config=config,
        options=TFPAEConfig.model_construct(**meta["options"]),
        wl_dim=wl_dim,
        batch_size=1,
        colourlaw=None,
        input_wavelength=None,
        input_sigma=None,
        input_throughput=None,
        input_effective_wavelength=None,
        input_spectra_mask=None,
        input_phot_mask=None,
    )
    pae = TFPAEModel(cast("PAE", step))

    # Create the weights: the training `spec_dim` is the width of two hidden layers
    masks = {
        "mask": tf.ones((1, spec_dim, wl_dim), dtype=tf.bool),
        "sn_mask": tf.ones((1, 1, 1), dtype=tf.bool),
        "spec_mask": tf.ones((1, spec_dim, 1), dtype=tf.bool),
        "wl_mask": tf.ones((1, spec_dim, wl_dim), dtype=tf.bool),
    }
    pae.encoder(tf.zeros((1, spec_dim, 1 + wl_dim)), **masks)
    pae.decoder(tf.zeros((1, spec_dim, 1 + pae.n_pae_latents)), **masks)
    return pae


# --- Files ----------------------------------------------------------------------------
def save_model(
    path: "Path", artefacts: "LiveArtefacts", data: "DataStepResult"
) -> None:
    """Export the PAE, NFlow and training statistics of this run to `path`."""
    pae, nflow = artefacts.pae, artefacts.nflow
    data_bounds = {bound: getattr(data, bound) for bound in ("min_phase", "max_phase")}
    if not np.all(np.isfinite(list(data_bounds.values()))):
        msg = (
            "A model file needs a finite data `min_phase` and `max_phase`, "
            f"not {data_bounds}"
        )
        raise ValueError(msg)

    r, sigma_ref, _, _, centers = artefacts.recon_error(None)
    arrays: dict[str, npt.NDArray[Any]] = {
        "wavelength": np.asarray(data.data.wavelength[0, 0]),
        "recon_error": np.asarray(r),
        "sigma_ref": np.asarray(sigma_ref),
        "recon_error_centers": np.asarray(centers),
    }
    data.data.clear()
    for subset in SUBSETS:
        if np.any(getattr(nflow, f"{subset}_mask")):
            arrays[f"u_latent_bounds_{subset}"] = np.asarray(
                artefacts.u_latent_bounds(subset)
            )
    if pae.physical_latents:
        arrays["physical_latent_stats"] = artefacts.physical_latent_stats()

    options = nflow.options
    meta = {
        "format": FORMAT_VERSION,
        "version": version("supaernova"),
        "data": data_bounds,
        "bounds": {bound: float(getattr(artefacts, bound)) for bound in BOUNDS},
        "delta_m_support": artefacts.delta_m_support(),
        "pae": {
            "options": _pae_options(pae.options),
            "spec_dim": int(pae.stage.data.amplitude.shape[1]),
            "wl_dim": int(pae.decoder.wl_dim),
        },
        "nflow": {
            "n_u_latents": int(nflow.n_u_latents),
            "physical_latents": bool(nflow.physical_latents),
            "n_layers": int(options.n_layers),
            "n_hidden_units": int(options.n_hidden_units),
            "activation": None
            if options.activation is None
            else _portable_activation(options.activation),
            "batch_normalisation": bool(options.batch_normalisation),
            "sas_scale": float(options.sinh_arcsinh_lr_scale),
        },
    }
    pae.stage.data.clear()

    arrays |= _get_weights("pae", _pae_slots(pae))
    arrays |= _get_weights("nflow", _flow_slots(nflow))

    path.parent.mkdir(parents=True, exist_ok=True)
    # Write then rename, so an interrupted export doesn't leave a truncated file
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as io:
        np.savez_compressed(io, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(path)


def load_model(
    path: "Path", *, name: str, log: "Logger", config: "GlobalConfig"
) -> FileArtefacts:
    """Restore the models and statistics of a model file written by `save_model`."""
    from supaernova.steps.nflow.tf import TFNFlowInference

    with np.load(path, allow_pickle=False) as io:
        arrays = dict(io.items())
    if "meta" not in arrays:
        msg = f"{path} is not a model file"
        raise ValueError(msg)
    meta = json.loads(str(arrays.pop("meta")))
    if meta["format"] != FORMAT_VERSION:
        msg = (
            f"{path} has model file format {meta['format']} (written by supaernova "
            f"{meta['version']}), but this version reads format {FORMAT_VERSION}"
        )
        raise ValueError(msg)

    pae = _build_pae(meta["pae"], name=name, log=log, config=config)
    nflow = TFNFlowInference(**meta["nflow"])
    _set_weights("pae", _pae_slots(pae), arrays)
    _set_weights("nflow", _flow_slots(nflow), arrays)

    stats = {k: v for k, v in arrays.items() if "/" not in k}
    return FileArtefacts(pae=pae, nflow=nflow, meta=meta, stats=stats)
