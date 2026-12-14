# Copyright 2025 Patrick Armstrong
import importlib
from collections.abc import Callable
from typing import Annotated, Any, ClassVar

import numpy as np
from numpy import typing as npt
from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from supaernova.analysis.distribution import DistributionPlot
from supaernova.configs.steps import StepAnalysis, StepResult
from supaernova.configs.steps.data import DataStepConfig
from supaernova.configs.steps.models import BackendConfig, ModelConfig
from supaernova.configs.steps.pae import PAEStepConfig


class NFlowModelResult(StepResult):
    ind: npt.NDArray[np.int64]
    sn_name: npt.NDArray[np.str_]
    spectra_id: npt.NDArray[np.str_]
    z_latents: npt.NDArray[np.float64]
    z_cov_latents: npt.NDArray[np.float64]
    u_latents: npt.NDArray[np.float64]
    u_to_z_latents: npt.NDArray[np.float64]
    log_prob: npt.NDArray[np.float64]


class NFlowStepResult(StepResult):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    models: dict[str, NFlowModelResult]
    model: Any
    min_redshift: float
    max_redshift: float
    min_phase: float
    max_phase: float
    min_wavelength: float
    max_wavelength: float
    # --- Optional ---
    # === Model Validators ===
    # --- Before ---
    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


class NFlowStepAnalysis(StepAnalysis):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    # --- Optional ---
    plot_z_latents: DistributionPlot | list[DistributionPlot] | None = None
    plot_u_latents: DistributionPlot | list[DistributionPlot] | None = None
    plot_latents: DistributionPlot | list[DistributionPlot] | None = None
    plot_latent_steps: DistributionPlot | list[DistributionPlot] | None = None
    # === Model Validators ===
    # --- Before ---
    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


class NFlowConfig(BackendConfig):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Previous Stages ---
    data: str | int = 0
    pae: str | int = 0
    # --- Required ---
    physical_latents: bool
    n_layers: PositiveInt
    n_hidden_units: PositiveInt
    validation_frac: Annotated[float, Field(ge=0, le=1)]
    n_batches: PositiveInt
    # --- Optional ---
    analysis: NFlowStepAnalysis | None = None
    debug: bool = False
    profile: bool = True
    kfold: int = 0
    save_best: bool = False
    repeats: PositiveInt = 1
    # Epochs per compiled call (0 = Keras `fit`, one Python round trip per epoch). With n_batches = 1 each epoch is a
    # single full-batch step, so a chunk runs `chunk_epochs` of them in one `tf.function` loop, and validation, logging
    # and early stopping then happen only at chunk ends (patience is checked to the nearest chunk). Same maths as `fit`;
    # the TensorBoard curves have one point per chunk and BackupAndRestore is not used.
    chunk_epochs: NonNegativeInt = 500
    # Compile the training step with XLA (AND-ed with the global `JIT_COMPILE`). Same maths, so results move only at
    # rounding level (amplified by long training). The flow's permutations are `GatherPermute`s, so this is also correct
    # on GPU (`tfb.Permute.inverse` is not under XLA-GPU).
    jit_compile: bool = True
    # Validate every `validation_freq` epochs (Keras `fit` only); `patience` counts epochs. Chunked training
    # validates once per chunk instead.
    validation_freq: PositiveInt = 10

    epochs: PositiveInt = 60000
    patience: PositiveFloat | PositiveInt = 1.0  # Never early-stop
    lr: PositiveFloat = 0.00001
    lr_decay_steps: PositiveInt | PositiveFloat = 100000
    lr_decay_rate: PositiveFloat = 0.1

    loss_covariance_penalty: NonNegativeFloat = 1

    batch_normalisation: bool = False
    # Scale on the learnable sinh-arcsinh (skew, tail weight) parameters of ΔAᵥ; under Adam this is the same as a
    # `sinh_arcsinh_lr_scale` x larger learning rate for just those two parameters.
    sinh_arcsinh_lr_scale: PositiveFloat = 30.0

    min_redshift: float | None = None
    max_redshift: float | None = None
    min_train_redshift: float | None = None
    max_train_redshift: float | None = None
    min_test_redshift: float | None = None
    max_test_redshift: float | None = None
    min_val_redshift: float | None = None
    max_val_redshift: float | None = None
    min_phase: float | None = None
    max_phase: float | None = None
    min_train_phase: float | None = None
    max_train_phase: float | None = None
    min_test_phase: float | None = None
    max_test_phase: float | None = None
    min_val_phase: float | None = None
    max_val_phase: float | None = None
    min_wavelength: float | None = None
    max_wavelength: float | None = None
    min_train_wavelength: float | None = None
    max_train_wavelength: float | None = None
    min_test_wavelength: float | None = None
    max_test_wavelength: float | None = None
    min_val_wavelength: float | None = None
    max_val_wavelength: float | None = None

    # === Model Validators ===
    # --- Before ---
    @classmethod
    @model_validator(mode="before")
    def _validate_bounds(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for var in ["redshift", "phase", "wavelength"]:
                min_bound = data.get(f"min_{var}")
                if min_bound == "inf":
                    min_bound = np.inf
                elif min_bound == "-inf":
                    min_bound = -np.inf
                max_bound = data.get(f"max_{var}")
                if max_bound == "inf":
                    max_bound = np.inf
                elif max_bound == "-inf":
                    max_bound = -np.inf
                if (
                    (min_bound is not None)
                    and (max_bound is not None)
                    and (max_bound <= min_bound)
                ):
                    err = f"`max_{var}`: {max_bound} is not strictly greater than `min_{var}`: {min_bound}"
                    cls._raise(err)
                data[f"min_{var}"] = min_bound
                data[f"max_{var}"] = max_bound
        return data

    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


class NFlowStepConfig(ModelConfig):
    # === Class Variables ===
    id: ClassVar[str] = "nflow"
    required_steps: ClassVar[list[str]] = [DataStepConfig.id, PAEStepConfig.id]
    model_backend: ClassVar[dict[str, Callable[[], type[NFlowConfig]]]] = {
        "TensorFlow": lambda: importlib.import_module(".tf", __package__).TFNFlowConfig
    }
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    base: NFlowConfig
    # --- Optional ---
    variants: list[NFlowConfig] | None = Field(None, validation_alias="variant")
    # === Model Validators ===
    # --- Before ---
    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


NFlowStepConfig.register_step(NFlowConfig)
