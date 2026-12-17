# Copyright 2025 Patrick Armstrong
import importlib
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, ClassVar

import numpy as np
from numpy import typing as npt
from pydantic import (
    AfterValidator,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

from supaernova.analysis.distribution import DistributionPlot
from supaernova.analysis.spectra import ComparisonPlot, ResidualSurfacePlot
from supaernova.configs.base import BaseConfig
from supaernova.configs.steps.data import DataStepConfig, LazySNPAEData
from supaernova.configs.steps.models import BackendConfig, ModelConfig
from supaernova.configs.steps.steps import StepAnalysis, StepResult
from supaernova.utils.lazy import LazyLambda, LazyObj


def clear(value: LazyObj) -> LazyObj:
    value.clear()
    return value


class PAEStage(BaseConfig):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    stage: PositiveInt
    prev_stage: PositiveInt | None
    name: str
    fname: str
    epochs: PositiveInt
    patience: PositiveFloat | PositiveInt
    start_from_epoch: NonNegativeFloat | NonNegativeInt | None = None
    debug: bool
    profile: bool
    learning_rate: PositiveFloat
    learning_rate_decay_steps: PositiveInt
    learning_rate_decay_rate: PositiveFloat
    learning_rate_weight_decay_rate: PositiveFloat

    data: Annotated[LazySNPAEData, AfterValidator(clear)]
    mask: npt.NDArray[np.bool_]
    sn_mask: npt.NDArray[np.bool_]
    spec_mask: npt.NDArray[np.bool_]
    wl_mask: npt.NDArray[np.bool_]

    train_data: Annotated[LazySNPAEData, AfterValidator(clear)]
    train_mask: npt.NDArray[np.bool_]
    train_sn_mask: npt.NDArray[np.bool_]
    train_spec_mask: npt.NDArray[np.bool_]
    train_wl_mask: npt.NDArray[np.bool_]

    test_data: Annotated[LazySNPAEData, AfterValidator(clear)]
    test_mask: npt.NDArray[np.bool_]
    test_sn_mask: npt.NDArray[np.bool_]
    test_spec_mask: npt.NDArray[np.bool_]
    test_wl_mask: npt.NDArray[np.bool_]

    val_data: Annotated[LazySNPAEData, AfterValidator(clear)]
    val_mask: npt.NDArray[np.bool_]
    val_sn_mask: npt.NDArray[np.bool_]
    val_spec_mask: npt.NDArray[np.bool_]
    val_wl_mask: npt.NDArray[np.bool_]

    # --- Optional ---
    savepath: Path | None = None
    loadpath: Path | None = None
    # === Model Validators ===
    # --- Before ---
    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


class PAEStageResult(StepResult):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    stage: int
    ind: npt.NDArray[np.int64]
    sn_name: npt.NDArray[np.str_]
    spectra_id: npt.NDArray[np.str_]
    input_amp: npt.NDArray[np.float64]
    input_d_amp: npt.NDArray[np.float64]
    input_phase: npt.NDArray[np.float64]
    input_mask: npt.NDArray[np.float64]
    input_sn_mask: npt.NDArray[np.float64]
    input_spec_mask: npt.NDArray[np.float64]
    input_wl_mask: npt.NDArray[np.float64]
    input_colourlaw: npt.NDArray[np.float64] | None
    latents: npt.NDArray[np.float64]
    output_amp: npt.NDArray[np.float64]
    diff_amp: npt.NDArray[np.float64]
    loss: float
    pred_loss: float
    model_loss: float
    resid_loss: float
    delta_loss: float
    cov_loss: float
    # --- Optional ---
    # === Model Validators ===
    # --- Before ---
    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


class LazyPAEStageResult(LazyLambda[PAEStageResult, PAEStageResult]):
    pass


class PAEStepResult(StepResult):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    model: Any
    stages: dict[
        str,
        dict[str, Annotated[LazyPAEStageResult, AfterValidator(clear)]],
    ]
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


class PAEStepAnalysis(StepAnalysis):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    # --- Optional ---
    plot_comparison: ComparisonPlot | list[ComparisonPlot] | None = None
    plot_surface: ResidualSurfacePlot | list[ResidualSurfacePlot] | None = None
    plot_latents: DistributionPlot | list[DistributionPlot] | None = None
    # === Model Validators ===
    # --- Before ---
    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


class PAEConfig(BackendConfig):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Previous Stages ---
    data: str | int = 0
    # --- Required ---
    physical_latents: bool
    seperate_latent_training: bool
    seperate_z_latent_training: bool
    validation_frac: Annotated[float, Field(ge=0, le=1)]
    n_batches: PositiveInt

    # --- Optional ---
    analysis: PAEStepAnalysis | None = None
    debug: bool = False
    # Compile the training step with XLA (AND-ed with the global `JIT_COMPILE`). Same maths, rounding-level changes
    # that staged training amplifies. About 17% faster per epoch on GPU but 7% slower on CPU, plus a compile per stage.
    jit_compile: bool = True
    profile: bool = True
    kfold: int = 0
    encode_dims: tuple[PositiveInt, ...] = (256, 128)
    decode_dims: tuple[PositiveInt, ...] = ()
    n_z_latents: PositiveInt = 3
    batch_normalisation: bool = False
    dropout: Annotated[float, Field(ge=0, le=1)] = 0
    save_best: bool = False

    min_redshift: float | None = 0.02
    max_redshift: float | None = 1.0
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

    phase_offset_scale: float = -0.02
    amplitude_offset_scale: NonNegativeFloat = 1.0
    # Number of spectra masked per SN is `mask_fraction * n_real`, drawn over all `n_spectra` slots
    # (padding included), so only ~ count * n_real / n_slots real spectra are masked.
    mask_fraction: Annotated[float, Field(ge=0, le=1)] = 1.0
    loss_residual_penalty: NonNegativeFloat = 0
    loss_delta_av_penalty: NonNegativeFloat = 0
    loss_delta_m_penalty: NonNegativeFloat = 0
    loss_delta_p_penalty: NonNegativeFloat = 0
    loss_covariance_penalty: NonNegativeFloat = 50000
    # Penalty on the *nonlinear* dependence of the physical latents, the quadratic counterpart of the covariance term:
    # ΔM against the squares and products of (ΔAv, z), and (if `loss_nl_quad_delta_av`) ΔAv against those of z.
    # Same scale as `loss_covariance_penalty` (50000 is the same strength per pair). 0 disables it.
    loss_nl_quad_penalty: NonNegativeFloat = 0
    loss_nl_quad_delta_av: bool = True
    loss_clip_delta: PositiveFloat = 25
    # Validate every `validation_freq` epochs (Keras `fit`). Early stopping only sees validated epochs, so
    # it can only stop on one (`patience` stays in epochs, rounded up to a whole number of validations).
    validation_freq: PositiveInt = 10

    # Per stage, `<stage>_patience` and `<stage>_start_from_epoch` follow the same convention:
    # a float is a fraction of the stage's epochs, an int is an absolute number of epochs.
    # Early stopping only watches val_loss from `start_from_epoch` onwards, then stops after
    # `patience` epochs without improvement. None means `start_from_epoch = patience`
    # (a stage then runs for at least 2 * patience). 0 allows stopping from the first epoch.
    delta_av_epochs: PositiveInt = 1000
    delta_av_patience: PositiveFloat | PositiveInt = 0.5  # Run for 100%
    delta_av_start_from_epoch: NonNegativeFloat | NonNegativeInt | None = None
    delta_av_lr: PositiveFloat = 0.005
    delta_av_lr_decay_steps: PositiveInt | PositiveFloat = 1.0
    delta_av_lr_decay_rate: PositiveFloat = 0.1
    delta_av_lr_weight_decay_rate: PositiveFloat = 0.0001

    zs_epochs: PositiveInt = 2000
    zs_patience: PositiveFloat | PositiveInt = 0.5  # Run for 100%
    zs_start_from_epoch: NonNegativeFloat | NonNegativeInt | None = None
    zs_lr: PositiveFloat = 0.005
    zs_lr_decay_steps: PositiveInt | PositiveFloat = 1.0
    zs_lr_decay_rate: PositiveFloat = 0.1
    zs_lr_weight_decay_rate: PositiveFloat = 0.0001

    # ΔM is trained before Δp: 5000 epochs, lr decaying over the run, runs for half the epochs
    delta_m_epochs: PositiveInt = 5000
    delta_m_patience: PositiveFloat | PositiveInt = 0.5
    delta_m_start_from_epoch: NonNegativeFloat | NonNegativeInt | None = 0.5
    delta_m_lr: PositiveFloat = 0.005
    delta_m_lr_decay_steps: PositiveInt | PositiveFloat = 1.0
    delta_m_lr_decay_rate: PositiveFloat = 0.1
    delta_m_lr_weight_decay_rate: PositiveFloat = 0.0001

    # Δp is trained last: long, stops after 5% idle epochs
    delta_p_epochs: PositiveInt = 100000
    delta_p_patience: PositiveFloat | PositiveInt = 0.05
    delta_p_start_from_epoch: NonNegativeFloat | NonNegativeInt | None = 0.05
    delta_p_lr: PositiveFloat = 0.001
    delta_p_lr_decay_steps: PositiveInt | PositiveFloat = 0.1
    delta_p_lr_decay_rate: PositiveFloat = 0.1
    delta_p_lr_weight_decay_rate: PositiveFloat = 0.0001

    final_epochs: PositiveFloat = 15000
    final_patience: PositiveFloat | PositiveInt = 0.5  # Run for 100%
    final_start_from_epoch: NonNegativeFloat | NonNegativeInt | None = None
    final_lr: PositiveFloat = 0.005
    final_lr_decay_steps: PositiveInt | PositiveFloat = 0.025
    final_lr_decay_rate: PositiveFloat = 0.95
    final_lr_weight_decay_rate: PositiveFloat = 0.0001

    # === Model Validators ===
    # --- Before ---
    @model_validator(mode="before")
    @classmethod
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
    @model_validator(mode="after")
    def _validate_decode_dims(self):
        if len(self.decode_dims) == 0:
            self.decode_dims = tuple(reversed(self.encode_dims))
        if not all(x < y for x, y in itertools.pairwise(self.decode_dims)):
            err = f"`decode_dims`: {self.decode_dims} is not monotonically decreasing"
            self._raise(err)
        return self

    @model_validator(mode="after")
    def _validate_n_latents(self):
        if not self.physical_latents and self.n_z_latents == 0:
            err = "You must specify either non-zero `n_z_latents`, or `physical_latents=True`. With both `physical_latents=False` and `n_z_latents=0, there will be no latents to train at all!"
            self._raise(err)
        return self

    # === Field Validators ===
    # --- Before ---
    @field_validator("encode_dims", mode="before")
    @classmethod
    def _validate_encode_dims(
        cls, value: tuple[PositiveInt, ...]
    ) -> tuple[PositiveInt, ...]:
        if len(value) == 0:
            err = "`encode_dims` can not be empty"
            cls._raise(err)
        if not all(x > y for x, y in itertools.pairwise(value)):
            err = f"`encode_dims`: {value} is not monotonically decreasing"
            cls._raise(err)
        return value

    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


class PAEStepConfig(ModelConfig):
    # === Class Variables ===
    id: ClassVar[str] = "pae"
    required_steps: ClassVar[list[str]] = [DataStepConfig.id]
    model_backend: ClassVar[dict[str, Callable[[], type[PAEConfig]]]] = {
        "TensorFlow": lambda: importlib.import_module(".tf", __package__).TFPAEConfig
    }
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    base: PAEConfig
    # --- Optional ---
    variants: list[PAEConfig] | None = Field(None, validation_alias="variant")
    # === Model Validators ===
    # --- Before ---
    # --- After ---
    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    # === Static Methods ===


PAEStepConfig.register_step(PAEConfig)
