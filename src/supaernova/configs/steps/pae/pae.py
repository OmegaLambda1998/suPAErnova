# Copyright 2025 Patrick Armstrong
import importlib
import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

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
from supaernova.analysis.spectra import ComparisonPlot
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
    restore_best_weights: bool = False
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
    profile: bool = True
    kfold: int = 0
    architecture: Literal["dense", "convolutional"] = "dense"
    encode_dims: tuple[PositiveInt, ...] = (256, 128)
    decode_dims: tuple[PositiveInt, ...] = ()
    n_z_latents: PositiveInt = 3
    batch_normalisation: bool = False
    dropout: Annotated[float, Field(ge=0, le=1)] = 0
    save_best: bool = False
    # Train Δp before ΔM (stages ... zs -> Δp -> ΔM instead of ... zs -> ΔM -> Δp). Latents are
    # still stored in the order ΔAᵥ, zs, ΔM, Δp; only the order in which they are switched on
    # changes (see `latent_order`). Each stage keeps its schedule: the stage that now comes
    # fifth uses the `delta_p_*` settings and the sixth the `delta_m_*` ones, so a swapped run
    # must also swap the schedules in its config.
    delta_p_first: bool = True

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
    mask_fraction: Annotated[float, Field(ge=0, le=1)] = 0.1
    loss_residual_penalty: NonNegativeFloat = 0
    loss_delta_av_penalty: NonNegativeFloat = 0
    loss_delta_m_penalty: NonNegativeFloat = 0
    loss_delta_p_penalty: NonNegativeFloat = 0
    loss_covariance_penalty: NonNegativeFloat = 50000
    loss_decorrelate_all: bool = True
    # Only read if `loss_decorrelate_all` is false (then z-z pairs are exempt by default)
    loss_decorrelate_dust: bool = True  # Penalise ΔAᵥ-z pairs
    loss_decorrelate_z: bool = False  # Penalise z-z pairs
    # Only penalise the part of each squared correlation above the finite-sample
    # floor 1 / (N - 1), instead of pushing every r to exactly zero
    loss_covariance_deadzone: bool = False
    # If the *last* stage stops early, keep its best (lowest val_loss) weights instead of the
    # final epoch's. Earlier stages always keep their final epoch, which the next stage then
    # starts from. With `validation_frac = 0` val_loss is the test set, so choosing the best
    # epoch selects on test data: that is why this is limited to the last stage. Off by default:
    # the best epoch of the (noisy) Δp stage was a lucky early epoch that changed from rerun to
    # rerun (139 vs 1032) and gave a worse train loss than the end of the ΔM stage.
    last_stage_restore_best: bool = False
    loss_clip_delta: PositiveFloat = 25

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

    # ΔM is trained second (after Δp, see `delta_p_first`): long, stops after 5% idle epochs
    delta_m_epochs: PositiveInt = 100000
    delta_m_patience: PositiveFloat | PositiveInt = 0.05
    delta_m_start_from_epoch: NonNegativeFloat | NonNegativeInt | None = 0
    delta_m_lr: PositiveFloat = 0.001
    delta_m_lr_decay_steps: PositiveInt | PositiveFloat = 0.1
    delta_m_lr_decay_rate: PositiveFloat = 0.1
    delta_m_lr_weight_decay_rate: PositiveFloat = 0.0001

    # Δp is trained first (see `delta_p_first`): 5000 epochs, lr decaying over the run, runs for half the epochs
    delta_p_epochs: PositiveInt = 5000
    delta_p_patience: PositiveFloat | PositiveInt = 0.5
    delta_p_start_from_epoch: NonNegativeFloat | NonNegativeInt | None = 0.5
    delta_p_lr: PositiveFloat = 0.005
    delta_p_lr_decay_steps: PositiveInt | PositiveFloat = 1.0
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

    @model_validator(mode="after")
    def _validate_delta_p_first(self):
        if self.delta_p_first and not (
            self.physical_latents and self.seperate_latent_training
        ):
            err = "`delta_p_first` needs `physical_latents` and `seperate_latent_training`"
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
    @property
    def latent_order(self) -> tuple[int, ...]:
        """Storage index of the latent switched on at each training stage.

        Latents are stored as ΔAᵥ, z1..zn, ΔM, Δp. Training stage k activates
        ``latent_order[:k]``. Identity unless `delta_p_first`, which swaps ΔM and Δp.
        """
        n = self.n_z_latents + (3 if self.physical_latents else 0)
        order = list(range(n))
        if self.delta_p_first and self.physical_latents:
            order[-2], order[-1] = order[-1], order[-2]
        return tuple(order)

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
