# Copyright 2025 Patrick Armstrong
import importlib
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import numpy as np

from supaernova.analysis import Plotter
from supaernova.analysis.distribution import DistributionPlotter
from supaernova.analysis.spectra import SpectraPlotter
from supaernova.configs.callbacks import callback
from supaernova.configs.steps.pae import (
    LazyPAEStageResult,
    PAEConfig,
    PAEStage,
    PAEStageResult,
    PAEStepAnalysis,
    PAEStepConfig,
    PAEStepResult,
)
from supaernova.steps.models import Model, ModelStep
from supaernova.steps.steps import PREFIX_SUBSET, SUBSET_PREFIX

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import ClassVar

    from numpy import typing as npt

    from supaernova.analysis import Axis, Figure
    from supaernova.configs.steps.data import DataStepResult, LazySNPAEData

    from .tf import TFPAEModel

    PAEModel = TFPAEModel


class PAE(ModelStep[PAEConfig]):
    def __init__(self, config: PAEConfig) -> None:
        super().__init__(config)

        # === Config Variables ===
        # --- Required ---
        self.physical_latents: bool = self.options.physical_latents
        self.n_physical_latents = 3 if self.physical_latents else 0
        self.seperate_latent_training: bool = self.options.seperate_latent_training
        self.seperate_z_latent_training: bool = self.options.seperate_z_latent_training
        self.validation_frac: float = self.options.validation_frac

        # --- Optional ---
        self.debug: bool = config.config.debug or self.options.debug
        self.profile: bool = self.options.profile
        self.n_z_latents: int = self.options.n_z_latents
        self.n_pae_latents = self.n_physical_latents + self.n_z_latents
        self.kfold: int = self.options.kfold

        self.stage_nums: list[int] = []
        s = 1
        if self.seperate_latent_training:
            if self.physical_latents:
                self.stage_nums.append(s)
                s += 1
            if self.seperate_z_latent_training:
                for i in range(self.n_z_latents):
                    s += i
                    self.stage_nums.append(s)
            else:
                s += self.n_z_latents
                self.stage_nums.append(s - 1)
            if self.physical_latents:
                self.stage_nums.append(s)
                self.stage_nums.append(s + 1)
        else:
            self.stage_nums.append(self.n_pae_latents)

        self.model_name: str = self.name.rsplit(maxsplit=1)[-1]
        self.ckpt_path: str = (
            f"{'best' if self.options.save_best else 'latest'}.model.checkpoint/"
        )

        # === Setup Variables ===
        self.setup_attributes: set[str] = {
            "data",
            "mask",
            "sn_mask",
            "spec_mask",
            "wl_mask",
            "train_data",
            "train_mask",
            "train_sn_mask",
            "train_spec_mask",
            "train_wl_mask",
            "test_data",
            "test_mask",
            "test_sn_mask",
            "test_spec_mask",
            "test_wl_mask",
            "val_data",
            "val_mask",
            "val_sn_mask",
            "val_spec_mask",
            "val_wl_mask",
            "min_redshift",
            "max_redshift",
            "min_train_redshift",
            "max_train_redshift",
            "min_test_redshift",
            "max_test_redshift",
            "min_val_redshift",
            "max_val_redshift",
            "min_phase",
            "max_phase",
            "min_train_phase",
            "max_train_phase",
            "min_test_phase",
            "max_test_phase",
            "min_val_phase",
            "max_val_phase",
            "min_wavelength",
            "max_wavelength",
            "min_train_wavelength",
            "max_train_wavelength",
            "min_test_wavelength",
            "max_test_wavelength",
            "min_val_wavelength",
            "max_val_wavelength",
            "stage_delta_av",
            "stage_zs",
            "stage_delta_m",
            "stage_delta_p",
            "stage_final",
            "run_stages",
        }

        # --- Previous Step Variables ---
        self.data: LazySNPAEData
        self.mask: npt.NDArray[np.bool_]
        self.sn_mask: npt.NDArray[np.bool_]
        self.spec_mask: npt.NDArray[np.bool_]
        self.wl_mask: npt.NDArray[np.bool_]

        self.train_data: LazySNPAEData
        self.train_mask: npt.NDArray[np.bool_]
        self.train_sn_mask: npt.NDArray[np.bool_]
        self.train_spec_mask: npt.NDArray[np.bool_]
        self.train_wl_mask: npt.NDArray[np.bool_]

        self.test_data: LazySNPAEData
        self.test_mask: npt.NDArray[np.bool_]
        self.test_sn_mask: npt.NDArray[np.bool_]
        self.test_spec_mask: npt.NDArray[np.bool_]
        self.test_wl_mask: npt.NDArray[np.bool_]

        self.val_data: LazySNPAEData
        self.val_mask: npt.NDArray[np.bool_]
        self.val_sn_mask: npt.NDArray[np.bool_]
        self.val_spec_mask: npt.NDArray[np.bool_]
        self.val_wl_mask: npt.NDArray[np.bool_]

        self.colourlaw: npt.NDArray[np.float64] | None
        self.input_wavelength: npt.NDArray[np.float64]
        self.input_sigma: npt.NDArray[np.float64]
        self.input_throughput: npt.NDArray[np.float64]
        self.input_effective_wavelength: npt.NDArray[np.float64]
        self.input_spectra_mask: npt.NDArray[np.float64]
        self.input_phot_mask: npt.NDArray[np.float64]

        # --- Bounds ---
        self.min_redshift: float
        self.max_redshift: float
        self.min_train_redshift: float
        self.max_train_redshift: float
        self.min_test_redshift: float
        self.max_test_redshift: float
        self.min_val_redshift: float
        self.max_val_redshift: float

        self.min_phase: float
        self.max_phase: float
        self.min_train_phase: float
        self.max_train_phase: float
        self.min_test_phase: float
        self.max_test_phase: float
        self.min_val_phase: float
        self.max_val_phase: float

        self.min_wavelength: float
        self.max_wavelength: float
        self.min_train_wavelength: float
        self.max_train_wavelength: float
        self.min_test_wavelength: float
        self.max_test_wavelength: float
        self.min_val_wavelength: float
        self.max_val_wavelength: float

        self.batch_size: int

        self.model: PAEModel

        # Data Dimensions
        self.sn_dim: int
        self.spec_dim: int
        self.wl_dim: int
        self.phase_dim: int = 1

        # PAE Stages
        self.stage_delta_av: PAEStage
        self.stage_zs: list[PAEStage]
        self.stage_delta_m: PAEStage
        self.stage_delta_p: PAEStage
        self.stage_final: PAEStage
        self.run_stages: list[PAEStage]

        # === Run / Save / Load Variables ===
        self._run_flag: bool
        self.run_attributes: set[str] = {"_run_flag"}
        self.save_attributes: set[str] = self.run_attributes
        self.load_attributes: set[str] = self.save_attributes

        # === Result Variables ===
        self.results: PAEStepResult

        # === Analysis Variables ===
        self.analysis: PAEStepAnalysis = self.options.analysis or PAEStepAnalysis()

    @override
    def _is_setup(self, *args: "Any", **kwargs: "Any") -> bool:
        for attr in self.setup_attributes:
            if not self.has_attributes([attr]):
                self.log.debug(f"{self.name} is not setup because {attr} is missing")
                return False
        return True

    @override
    def _setup(self, *args: Any, data: "DataStepResult", **kwargs: Any) -> None:
        # --- Previous Step Variables ---
        self.data = data.data
        self.colourlaw = data.colourlaw
        self.input_wavelength = data.data.wavelength
        self.input_sigma = data.data.sigma
        self.input_throughput = data.data.throughput
        self.input_effective_wavelength = data.data.effective_wavelength
        self.input_spectra_mask = data.data.spectra_mask
        self.input_phot_mask = data.data.phot_mask
        self.train_data = data.train_data[self.kfold % len(data.train_data)]
        self.test_data = data.test_data[self.kfold % len(data.test_data)]
        self.val_data = self.test_data
        if self.validation_frac > 0:
            ind_split = int(data.sn_dim * self.validation_frac)
            self.val_data.model_validate(
                {k: v[-ind_split:] for k, v in self.train_data.model_dump().items()}
            )
            self.train_data.model_validate(
                {k: v[:-ind_split] for k, v in self.train_data.model_dump().items()}
            )

        n_batches = self.options.n_batches
        self.batch_size = max(int(data.train_frac * data.sn_dim / n_batches), 1)

        # --- Bounds ---
        self.min_redshift = self.options.min_redshift or data.min_redshift
        self.max_redshift = self.options.max_redshift or data.max_redshift
        self.min_train_redshift = self.options.min_train_redshift or self.min_redshift
        self.max_train_redshift = self.options.max_train_redshift or self.max_redshift
        self.min_test_redshift = self.options.min_test_redshift or self.min_redshift
        self.max_test_redshift = self.options.max_test_redshift or self.max_redshift
        self.min_val_redshift = self.options.min_val_redshift or self.min_redshift
        self.max_val_redshift = self.options.max_val_redshift or self.max_redshift

        self.min_phase = self.options.min_phase or data.min_phase
        self.max_phase = self.options.max_phase or data.max_phase
        self.min_train_phase = self.options.min_train_phase or self.min_phase
        self.max_train_phase = self.options.max_train_phase or self.max_phase
        self.min_test_phase = self.options.min_test_phase or self.min_phase
        self.max_test_phase = self.options.max_test_phase or self.max_phase
        self.min_val_phase = self.options.min_val_phase or self.min_phase
        self.max_val_phase = self.options.max_val_phase or self.max_phase

        self.min_wavelength = self.options.min_wavelength or data.min_wavelength
        self.max_wavelength = self.options.max_wavelength or data.max_wavelength
        self.min_train_wavelength = (
            self.options.min_train_wavelength or self.min_wavelength
        )
        self.max_train_wavelength = (
            self.options.max_train_wavelength or self.max_wavelength
        )
        self.min_test_wavelength = (
            self.options.min_test_wavelength or self.min_wavelength
        )
        self.max_test_wavelength = (
            self.options.max_test_wavelength or self.max_wavelength
        )
        self.min_val_wavelength = self.options.min_val_wavelength or self.min_wavelength
        self.max_val_wavelength = self.options.max_val_wavelength or self.max_wavelength

        self.setup_data_masks()

        # Data Dimensions
        self.sn_dim = data.sn_dim
        self.spec_dim = data.spec_dim
        self.wl_dim = data.wl_dim

        # PAE Stages
        stage_data = {
            "data": self.data,
            "mask": self.mask,
            "sn_mask": self.sn_mask,
            "spec_mask": self.spec_mask,
            "wl_mask": self.wl_mask,
            "train_data": self.train_data,
            "train_mask": self.train_mask,
            "train_sn_mask": self.train_sn_mask,
            "train_spec_mask": self.train_spec_mask,
            "train_wl_mask": self.train_wl_mask,
            "test_data": self.test_data,
            "test_mask": self.test_mask,
            "test_sn_mask": self.test_sn_mask,
            "test_spec_mask": self.test_spec_mask,
            "test_wl_mask": self.test_wl_mask,
            "val_data": self.val_data,
            "val_mask": self.val_mask,
            "val_sn_mask": self.val_sn_mask,
            "val_spec_mask": self.val_spec_mask,
            "val_wl_mask": self.val_wl_mask,
            "debug": self.debug,
            "profile": self.profile,
        }

        delta_av_decay_steps = self.options.delta_av_lr_decay_steps
        if isinstance(delta_av_decay_steps, float):
            delta_av_decay_steps = int(
                delta_av_decay_steps * self.options.delta_av_epochs
            )
        self.stage_delta_av = PAEStage.model_validate(
            {
                "stage": 1,
                "prev_stage": None,
                "name": "ΔAᵥ",
                "fname": "delta_av",
                "epochs": self.options.delta_av_epochs,
                "patience": self.options.delta_av_patience,
                "start_from_epoch": self.options.delta_av_start_from_epoch,
                "learning_rate": self.options.delta_av_lr,
                "learning_rate_decay_steps": delta_av_decay_steps,
                "learning_rate_decay_rate": self.options.delta_av_lr_decay_rate,
                "learning_rate_weight_decay_rate": self.options.delta_av_lr_weight_decay_rate,
                **stage_data,
            }
        )

        zs_decay_steps = self.options.zs_lr_decay_steps
        if isinstance(zs_decay_steps, float):
            zs_decay_steps = int(zs_decay_steps * self.options.zs_epochs)
        z0 = 2 if self.physical_latents else 1
        self.stage_zs = [
            PAEStage.model_validate(
                {
                    "stage": z0 + i,
                    "prev_stage": z0 + i - 1,
                    "name": f"z{i + 1}",
                    "fname": f"z{i + 1}",
                    "epochs": self.options.zs_epochs,
                    "patience": self.options.zs_patience,
                    "start_from_epoch": self.options.zs_start_from_epoch,
                    "learning_rate": self.options.zs_lr,
                    "learning_rate_decay_steps": zs_decay_steps,
                    "learning_rate_decay_rate": self.options.zs_lr_decay_rate,
                    "learning_rate_weight_decay_rate": self.options.zs_lr_weight_decay_rate,
                    **stage_data,
                }
            )
            for i in range(self.n_z_latents)
        ]
        if not self.seperate_z_latent_training:
            self.stage_zs = self.stage_zs[-1:]
            self.stage_zs[0].prev_stage = 1
            self.stage_zs[0].name = "zs"

        delta_m_decay_steps = self.options.delta_m_lr_decay_steps
        if isinstance(delta_m_decay_steps, float):
            delta_m_decay_steps = int(delta_m_decay_steps * self.options.delta_m_epochs)
        self.stage_delta_m = PAEStage.model_validate(
            {
                "stage": z0 + self.n_z_latents,
                "prev_stage": z0 + self.n_z_latents - 1,
                "name": "Δℳ",
                "fname": "delta_m",
                "epochs": self.options.delta_m_epochs,
                "patience": self.options.delta_m_patience,
                "start_from_epoch": self.options.delta_m_start_from_epoch,
                "learning_rate": self.options.delta_m_lr,
                "learning_rate_decay_steps": delta_m_decay_steps,
                "learning_rate_decay_rate": self.options.delta_m_lr_decay_rate,
                "learning_rate_weight_decay_rate": self.options.delta_m_lr_weight_decay_rate,
                **stage_data,
            }
        )

        delta_p_decay_steps = self.options.delta_p_lr_decay_steps
        if isinstance(delta_p_decay_steps, float):
            delta_p_decay_steps = int(delta_p_decay_steps * self.options.delta_p_epochs)
        self.stage_delta_p = PAEStage.model_validate(
            {
                "stage": z0 + self.n_z_latents + 1,
                "prev_stage": z0 + self.n_z_latents,
                "name": "Δp",
                "fname": "delta_p",
                "epochs": self.options.delta_p_epochs,
                "patience": self.options.delta_p_patience,
                "start_from_epoch": self.options.delta_p_start_from_epoch,
                "learning_rate": self.options.delta_p_lr,
                "learning_rate_decay_steps": delta_p_decay_steps,
                "learning_rate_decay_rate": self.options.delta_p_lr_decay_rate,
                "learning_rate_weight_decay_rate": self.options.delta_p_lr_weight_decay_rate,
                **stage_data,
            }
        )

        final_decay_steps = self.options.final_lr_decay_steps
        if isinstance(final_decay_steps, float):
            final_decay_steps = int(final_decay_steps * self.options.final_epochs)
        self.stage_final = PAEStage.model_validate(
            {
                "stage": self.n_pae_latents,
                "prev_stage": None,
                "name": "Final",
                "fname": "final",
                "epochs": self.options.final_epochs,
                "patience": self.options.final_patience,
                "start_from_epoch": self.options.final_start_from_epoch,
                "learning_rate": self.options.final_lr,
                "learning_rate_decay_steps": final_decay_steps,
                "learning_rate_decay_rate": self.options.final_lr_decay_rate,
                "learning_rate_weight_decay_rate": self.options.final_lr_weight_decay_rate,
                **stage_data,
            }
        )

        if self.physical_latents:
            self.run_stages = [
                self.stage_delta_av,
                *self.stage_zs,
                self.stage_delta_m,
                self.stage_delta_p,
            ]
        else:
            self.run_stages = self.stage_zs

        if not self.seperate_latent_training:
            self.run_stages = [self.stage_final]

    @override
    def _has_run(self, *args: "Any", **kwargs: "Any") -> bool:
        return self.has_attributes(self.run_attributes)

    @override
    def _run(self, *args: Any, **kwargs: Any) -> None:
        savepath: Path | None = None
        for i, stage in enumerate(self.run_stages):
            self.model = self.model.__class__(self)
            self.log.debug(f"Starting PAEStage {i}: {stage.name}")
            if savepath is not None:
                stage.loadpath = savepath
            savepath = (
                self.paths.results / self.model_name / f"{stage.stage}_{stage.fname}"
            )
            stage.savepath = savepath

            ckpt_path = savepath / self.ckpt_path
            # Don't retrain stages if you don't need to
            if self.force or not (ckpt_path.exists() and any(ckpt_path.iterdir())):
                self.model.train_model(stage)
                self.model.save_checkpoint(savepath)

        self._run_flag = True

    @override
    def _is_saved(self, *args: Any, **kwargs: Any) -> bool:
        final_savepath = self.paths.results / self.model_name / self.ckpt_path
        if not (final_savepath.exists() and any(final_savepath.iterdir())):
            self.log.debug(
                f"{self.name} is not saved as {final_savepath} does not exist"
            )
            return False
        return True

    @override
    def _save(self, *args: "Any", **kwargs: "Any") -> None:
        self.model = self.model.__class__(self)
        final_savepath = self.paths.results / self.model_name / self.ckpt_path
        final_stage = self.run_stages[-1]
        final_stage.prev_stage = None
        self.model.stage = final_stage
        savepath = (
            self.paths.results
            / self.model_name
            / f"{final_stage.stage}_{final_stage.fname}"
        )
        self.model.load_checkpoint(savepath, reset_weights=False)
        self.log.debug(f"Saving final PAE model weights to {final_savepath}")
        if not final_savepath.exists(follow_symlinks=False):
            file_path = savepath / self.ckpt_path
            rel_path = file_path.relative_to(final_savepath.parent, walk_up=True)
            final_savepath.symlink_to(rel_path)

    @override
    def _load(self, *args: Any, **kwargs: Any) -> None:
        self.model = self.model.__class__(self)
        final_stage = self.run_stages[-1]
        final_stage.prev_stage = None
        self.model.stage = final_stage
        final_loadpath = self.paths.results / self.model_name
        self.log.debug(f"Loading final PAE model weights from {final_loadpath}")
        self.model.load_checkpoint(final_loadpath, reset_weights=False)
        self._run_flag = True

    @override
    def _has_results(self, *args: "Any", **kwargs: "Any") -> bool:
        return self.has_attributes(["results"])

    @override
    def _result(self, *args: Any, **kwargs: Any) -> None:
        pae_results = {}
        pae_results["min_redshift"] = self.min_redshift
        pae_results["max_redshift"] = self.max_redshift
        pae_results["min_phase"] = self.min_phase
        pae_results["max_phase"] = self.max_phase
        pae_results["min_wavelength"] = self.min_wavelength
        pae_results["max_wavelength"] = self.max_wavelength

        self._load(*args, **kwargs)

        pae_results["model"] = self.model

        self.log.debug("Calculating PAE results")

        def _stage_results(dt: str, stage: PAEStage) -> "Callable[[], PAEStageResult]":
            data = getattr(self, f"{dt}data")
            input_ind = data.ind
            input_sn_name = data.sn_name
            input_spectra_id = data.spectra_id
            input_phase = data.time.astype(np.float32)
            input_amplitude = data.amplitude.astype(np.float32)
            input_d_amplitude = data.sigma.astype(np.float32)
            input_wavelength = data.wavelength
            input_throughput = data.throughput
            input_effective_wavelength = data.effective_wavelength
            input_spectra_mask = data.spectra_mask
            input_phot_mask = data.phot_mask
            data.clear()
            input_mask = getattr(self, f"{dt}mask").astype(np.bool)
            input_sn_mask = getattr(self, f"{dt}sn_mask").astype(np.bool)
            input_spec_mask = getattr(self, f"{dt}spec_mask").astype(np.bool)
            input_wl_mask = getattr(self, f"{dt}wl_mask").astype(np.bool)

            def _wrapped():
                self.model = self.model.__class__(self)
                savepath = (
                    self.paths.results
                    / self.model_name
                    / f"{stage.stage}_{stage.fname}"
                )
                stage.prev_stage = None
                self.model.stage = stage
                self.model.load_checkpoint(savepath, reset_weights=False)

                latents, output_amplitude = self.model(
                    (input_phase, input_amplitude),
                    mask=input_mask,
                    sn_mask=input_sn_mask,
                    spec_mask=input_spec_mask,
                    wl_mask=input_wl_mask,
                    wavelength=input_wavelength,
                    sigma=input_d_amplitude,
                    throughput=input_throughput,
                    effective_wavelength=input_effective_wavelength,
                    spectra_mask=input_spectra_mask,
                    phot_mask=input_phot_mask,
                )

                loss = self.model.compute_loss(
                    latents,
                    input_amplitude,
                    output_amplitude,
                    sample_weight=input_d_amplitude,
                    mask=input_mask,
                    sn_mask=input_sn_mask,
                    spec_mask=input_spec_mask,
                    wl_mask=input_wl_mask,
                )

                pred_loss = self.model.get_loss("loss_pred")
                model_loss = self.model.get_loss("loss_model")
                resid_loss = self.model.get_loss("loss_resid")
                delta_loss = self.model.get_loss("loss_delta")
                cov_loss = self.model.get_loss("loss_cov")

                results = {
                    "stage": stage.stage,
                    "ind": input_ind,
                    "sn_name": input_sn_name,
                    "spectra_id": input_spectra_id,
                    "input_amp": input_amplitude,
                    "input_d_amp": input_d_amplitude,
                    "input_phase": input_phase,
                    "input_mask": np.array(input_mask),
                    "input_sn_mask": np.array(input_sn_mask),
                    "input_spec_mask": np.array(input_spec_mask),
                    "input_wl_mask": np.array(input_wl_mask),
                    "input_colourlaw": self.model.decoder.colourlaw,
                    "latents": latents.numpy()[:, 0, :],
                    "output_amp": output_amplitude.numpy(),
                    "diff_amp": np.abs(input_amplitude - output_amplitude.numpy()),
                    "loss": loss,
                    "pred_loss": pred_loss,
                    "model_loss": model_loss,
                    "resid_loss": resid_loss,
                    "delta_loss": delta_loss,
                    "cov_loss": cov_loss,
                }
                return PAEStageResult.model_validate(results)

            return _wrapped

        dt_results: dict[str, dict[str, LazyPAEStageResult]] = {}
        for dt in SUBSET_PREFIX.values():
            model_results: dict[str, LazyPAEStageResult] = {}
            for stage in self.run_stages:
                model_results[str(stage.stage)] = LazyPAEStageResult(
                    _stage_results(dt, stage)
                )
            dt_results[PREFIX_SUBSET[dt]] = model_results

        pae_results["stages"] = dt_results

        self.results = PAEStepResult.model_validate(pae_results)
        for dt in self.results.stages.values():
            for stage_result in dt.values():
                stage_result.clear()

    @override
    def _was_analysed(self, *args: "Any", **kwargs: "Any") -> bool:
        for dt in SUBSET_PREFIX.values():
            for stage in self.stage_nums:
                if self.analysis.plot_comparison is not None:
                    if not isinstance(self.analysis.plot_comparison, list):
                        self.analysis.plot_comparison = [self.analysis.plot_comparison]
                    for opts in self.analysis.plot_comparison:
                        name = "comparison" if opts.name is None else opts.name
                        savepath = (
                            self.paths.plots
                            / PREFIX_SUBSET[dt]
                            / str(self.options.seed)
                            / str(stage)
                            / f"{name}.{opts.ext}"
                            if opts.savepath is None
                            else opts.savepath
                        )
                        if not savepath.exists():
                            self.log.debug(
                                f"{self.name} is missing analyses as {savepath} does not exist"
                            )
                            return False

                if self.analysis.plot_surface is not None:
                    if not isinstance(self.analysis.plot_surface, list):
                        self.analysis.plot_surface = [self.analysis.plot_surface]
                    for opts in self.analysis.plot_surface:
                        name = "surface" if opts.name is None else opts.name
                        for suffix in ("", "_residual") if opts.residual else ("",):
                            savepath = (
                                self.paths.plots
                                / PREFIX_SUBSET[dt]
                                / str(self.options.seed)
                                / str(stage)
                                / f"{name}{suffix}.{opts.ext}"
                                if opts.savepath is None
                                else opts.savepath
                            )
                            if not savepath.exists():
                                self.log.debug(
                                    f"{self.name} is missing analyses as {savepath} does not exist"
                                )
                                return False

                if self.analysis.plot_latents is not None:
                    if not isinstance(self.analysis.plot_latents, list):
                        self.analysis.plot_latents = [self.analysis.plot_latents]
                    for opts in self.analysis.plot_latents:
                        name = "latents" if opts.name is None else opts.name
                        savepath = (
                            self.paths.plots
                            / PREFIX_SUBSET[dt]
                            / str(self.options.seed)
                            / str(stage)
                            / f"{name}.{opts.ext}"
                            if opts.savepath is None
                            else opts.savepath
                        )
                        if not savepath.exists():
                            self.log.debug(
                                f"{self.name} is missing analyses as {savepath} does not exist"
                            )
                            return False

            if self.analysis.plot_comparison is not None:
                if not isinstance(self.analysis.plot_comparison, list):
                    self.analysis.plot_comparison = [self.analysis.plot_comparison]
                for opts in self.analysis.plot_comparison:
                    name = "comparison" if opts.name is None else opts.name
                    savepath = (
                        self.paths.plots
                        / PREFIX_SUBSET[dt]
                        / str(self.options.seed)
                        / f"{name}.{opts.ext}"
                        if opts.savepath is None
                        else opts.savepath
                    )
                    if not savepath.exists():
                        self.log.debug(
                            f"{self.name} is missing analyses as {savepath} does not exist"
                        )
                        return False

            if self.analysis.plot_latents is not None:
                if not isinstance(self.analysis.plot_latents, list):
                    self.analysis.plot_latents = [self.analysis.plot_latents]
                for opts in self.analysis.plot_latents:
                    name = "latents" if opts.name is None else opts.name
                    savepath = (
                        self.paths.plots
                        / PREFIX_SUBSET[dt]
                        / str(self.options.seed)
                        / f"{name}.{opts.ext}"
                        if opts.savepath is None
                        else opts.savepath
                    )
                    if not savepath.exists():
                        self.log.debug(
                            f"{self.name} is missing analyses as {savepath} does not exist"
                        )
                        return False

        return not self.analysis.force

    def _plot_comparison(
        self,
        dt: str,
        stage: PAEStage,
        input_mask: "npt.NDArray[np.bool_]",
        input_sn_mask: "npt.NDArray[np.bool_]",
        input_spec_mask: "npt.NDArray[np.bool_]",
        input_wl_mask: "npt.NDArray[np.bool_]",
        loss: "npt.NDArray[np.float64]",
        pred_loss: "npt.NDArray[np.float64]",
        output_amp: "npt.NDArray[np.float64]",
        *,
        fig: "list[Figure] | None" = None,
        ax: "list[Axis] | None" = None,
        savepath: str | Path | None = None,
        save: bool = True,
        force: bool = False,
        plot_base: bool = True,
    ) -> list[tuple["Figure | None", "Axis | None"]]:
        rtn = []
        if self.analysis.plot_comparison is not None:
            if not isinstance(self.analysis.plot_comparison, list):
                self.analysis.plot_comparison = [self.analysis.plot_comparison]
            for i, opts in enumerate(self.analysis.plot_comparison):
                o = opts.model_copy(deep=True)
                o.plot_base = o.plot_base and plot_base
                if o.name is None:
                    o.name = "comparison"
                if o.savepath is None:
                    o.savepath = (
                        (
                            self.paths.plots
                            / PREFIX_SUBSET[dt]
                            / str(self.model.seed)
                            / str(stage.stage)
                        )
                        if savepath is None
                        else Path(savepath)
                    )
                o.savepath.mkdir(parents=True, exist_ok=True)
                if (o.savepath / f"{o.name}.{o.ext}").exists() and not force:
                    rtn.append((None, None))
                    continue
                if not force:
                    self.log.debug(f"Plotting {o.name}")
                if o.plot_kwargs is None:
                    o.plot_kwargs = {
                        "label": f"{PREFIX_SUBSET[dt]}_{self.name}_{stage.name}\n(loss: {loss:.2E})\n(pred_loss: {pred_loss:.2E})",
                        "title": f"{PREFIX_SUBSET[dt]}_{self.name}_{stage.name} {o.name}",
                    }

                data = getattr(self, f"{dt}data")
                (
                    wl,
                    amplitude,
                    sigma,
                    _sn_name,
                    _time,
                    mask,
                    _sn_mask,
                    _spec_mask,
                    _wl_mask,
                ) = SpectraPlotter.prep(
                    data,
                    o,
                    mask=input_mask,
                    sn_mask=input_sn_mask,
                    spec_mask=input_spec_mask,
                    wl_mask=input_wl_mask,
                )
                o.base_wl = wl
                o.base_amp = amplitude
                o.base_sigma = sigma
                o.base_mask = np.logical_not(mask)

                data.amplitude = output_amp
                data.sigma = np.zeros_like(data.sigma)

                rtn.append(
                    SpectraPlotter.plot_comparison(
                        data,
                        o,
                        mask=input_mask,
                        sn_mask=input_sn_mask,
                        spec_mask=input_spec_mask,
                        wl_mask=input_wl_mask,
                        save=save,
                        force=force,
                        fig=fig[i] if fig is not None else None,
                        ax=ax[i] if ax is not None else None,
                    )
                )
        return rtn

    def _plot_surface(
        self,
        dt: str,
        stage: PAEStage,
        input_mask: "npt.NDArray[np.bool_]",
        input_sn_mask: "npt.NDArray[np.bool_]",
        input_spec_mask: "npt.NDArray[np.bool_]",
        input_wl_mask: "npt.NDArray[np.bool_]",
        output_amp: "npt.NDArray[np.float64]",
    ) -> None:
        """Pseudo-3D surface of the data (broad line) and the stage's reconstruction (narrow line)."""
        if self.analysis.plot_surface is None:
            return
        if not isinstance(self.analysis.plot_surface, list):
            self.analysis.plot_surface = [self.analysis.plot_surface]
        data = getattr(self, f"{dt}data")
        for opts in self.analysis.plot_surface:
            o = opts.model_copy(deep=True)
            if o.name is None:
                o.name = "surface"
            if o.savepath is None:
                o.savepath = (
                    self.paths.plots
                    / PREFIX_SUBSET[dt]
                    / str(self.model.seed)
                    / str(stage.stage)
                )
            o.savepath.mkdir(parents=True, exist_ok=True)
            self.log.debug(f"Plotting {o.name}")
            if o.plot_kwargs is None:
                o.plot_kwargs = {
                    "title": f"{PREFIX_SUBSET[dt]}_{self.name}_{stage.name} {o.name}"
                }
            SpectraPlotter.plot_surface(
                data,
                o,
                mask=input_mask,
                sn_mask=input_sn_mask,
                spec_mask=input_spec_mask,
                wl_mask=input_wl_mask,
                fit_amplitude=output_amp,
            )
            if o.residual:
                r = o.model_copy(deep=True)
                r.name = f"{o.name}_residual"
                if not (r.savepath / f"{r.name}.{r.ext}").exists():
                    SpectraPlotter.plot_surface(
                        data,
                        r,
                        mask=input_mask,
                        sn_mask=input_sn_mask,
                        spec_mask=input_spec_mask,
                        wl_mask=input_wl_mask,
                        fit_amplitude=output_amp,
                        residual=True,
                    )

    def _plot_latents(
        self,
        dt: str,
        stage: PAEStage,
        input_mask: "npt.NDArray[np.bool_]",
        input_sn_mask: "npt.NDArray[np.bool_]",
        input_spec_mask: "npt.NDArray[np.bool_]",
        input_wl_mask: "npt.NDArray[np.bool_]",
        labels: dict[int | str, str | dict[int, str]],
        chains: "Callable[[npt.NDArray[np.bool_]], dict[str, npt.NDArray[np.float64]] | npt.NDArray[np.float64]]",
        savepath: str | Path | None = None,
    ) -> None:
        if self.analysis.plot_latents is not None:
            if not isinstance(self.analysis.plot_latents, list):
                self.analysis.plot_latents = [self.analysis.plot_latents]
            for opts in self.analysis.plot_latents:
                o = opts.model_copy(deep=True)
                if o.labels is None:
                    o.labels = labels
                if o.name is None:
                    o.name = "latents"
                if o.savepath is None:
                    o.savepath = (
                        (
                            self.paths.plots
                            / PREFIX_SUBSET[dt]
                            / str(self.model.seed)
                            / str(stage.stage)
                        )
                        if savepath is None
                        else Path(savepath)
                    )
                o.savepath.mkdir(parents=True, exist_ok=True)
                if (o.savepath / f"{o.name}.{o.ext}").exists():
                    continue
                self.log.debug(f"Plotting {o.name}")
                if o.plot_kwargs is None:
                    o.plot_kwargs = {
                        "title": f"{PREFIX_SUBSET[dt]}_{self.name}_{stage.name}"
                    }

                data = getattr(self, f"{dt}data")
                (
                    _wl,
                    _amplitude,
                    _sigma,
                    _sn_name,
                    _time,
                    mask,
                    _sn_mask,
                    _spec_mask,
                    _wl_mask,
                ) = SpectraPlotter.prep(
                    data,
                    o,
                    mask=input_mask,
                    sn_mask=input_sn_mask,
                    spec_mask=input_spec_mask,
                    wl_mask=input_wl_mask,
                )

                # Determine which spectra to keep
                # Will mask out any spectrum with at least one masked wavelength within the valid wavelength range
                mask_spec = np.any(mask, axis=-1)

                # Determine which SNe to keep
                # Will mask out any SN with *no* unmasked spectra
                mask_sn = np.any(mask_spec, axis=-1)

                truth = {}
                for k, v in o.labels.items():
                    if isinstance(k, int):
                        if 0 not in truth:
                            truth[0] = {}
                        truth[0][v] = 0
                    else:
                        sub_truth = {}
                        for vv in v.values():
                            sub_truth[vv] = 0
                        truth[k] = sub_truth

                DistributionPlotter.plot_corner(
                    chains(mask_sn),
                    o,
                    statistics="cumulative" if o.reduce == "median" else o.reduce,
                    shade_alpha=0.0,
                    plot_cloud=True,
                    truth=truth,
                )

    @override
    def _analyse(self, *args: Any, **kwargs: Any) -> None:
        if self.analysis.skip:
            return
        labels = {}
        ind = 0
        if self.physical_latents:
            labels[0] = "ΔAᵥ"
            ind = 1
            labels[self.n_pae_latents - 2] = "Δℳ"
            labels[self.n_pae_latents - 1] = "Δp"
        for i in range(self.n_z_latents):
            labels[ind] = f"z{i + 1}"
            ind += 1

        for dt in SUBSET_PREFIX.values():
            for stage in self.run_stages:
                results = self.results.stages[PREFIX_SUBSET[dt]][str(stage.stage)]
                input_mask = results.input_mask
                input_sn_mask = results.input_sn_mask
                input_spec_mask = results.input_spec_mask
                input_wl_mask = results.input_wl_mask
                loss = results.loss
                pred_loss = results.pred_loss
                output_amp = results.output_amp
                latents = results.latents
                results.clear()

                self._plot_comparison(
                    dt,
                    stage,
                    input_mask,
                    input_sn_mask,
                    input_spec_mask,
                    input_wl_mask,
                    loss,
                    pred_loss,
                    output_amp,
                )

                self._plot_surface(
                    dt,
                    stage,
                    input_mask,
                    input_sn_mask,
                    input_spec_mask,
                    input_wl_mask,
                    output_amp,
                )

                # The latents switched on by this stage
                active = list(range(self.n_pae_latents)[: stage.stage])
                stage_labels = {j: labels[i] for j, i in enumerate(active)}

                def stage_chains(mask_sn, active=active):
                    return latents[:, active][mask_sn]

                self._plot_latents(
                    dt,
                    stage,
                    input_mask,
                    input_sn_mask,
                    input_spec_mask,
                    input_wl_mask,
                    stage_labels,
                    stage_chains,
                )

            stage = self.run_stages[0]
            results = self.results.stages[PREFIX_SUBSET[dt]][str(stage.stage)]
            input_mask = results.input_mask
            input_sn_mask = results.input_sn_mask
            input_spec_mask = results.input_spec_mask
            input_wl_mask = results.input_wl_mask
            loss = results.loss
            pred_loss = results.pred_loss
            output_amp = results.output_amp
            latents = results.latents
            results.clear()
            savepath = self.paths.plots / PREFIX_SUBSET[dt] / str(self.model.seed)

            if self.analysis.plot_latents is not None:
                dt_labels = {
                    stage.name: {
                        i: labels[i] for i in range(self.n_pae_latents)[: stage.stage]
                    }
                    for stage in self.run_stages
                }

                def dt_chains(mask_sn):
                    return {
                        stage.name: self.results.stages[PREFIX_SUBSET[dt]][
                            str(stage.stage)
                        ].latents[mask_sn]
                        for stage in self.run_stages
                    }

                self._plot_latents(
                    dt,
                    stage,
                    input_mask,
                    input_sn_mask,
                    input_spec_mask,
                    input_wl_mask,
                    dt_labels,
                    dt_chains,
                    savepath=savepath,
                )

            if self.analysis.plot_comparison is not None:
                figs, axes = zip(
                    *self._plot_comparison(
                        dt,
                        stage,
                        input_mask,
                        input_sn_mask,
                        input_spec_mask,
                        input_wl_mask,
                        loss,
                        pred_loss,
                        output_amp,
                        savepath=savepath,
                        save=False,
                        force=True,
                    ),
                    strict=True,
                )

                for stage in self.run_stages[1:]:
                    results = self.results.stages[PREFIX_SUBSET[dt]][str(stage.stage)]
                    input_mask = results.input_mask
                    input_sn_mask = results.input_sn_mask
                    input_spec_mask = results.input_spec_mask
                    input_wl_mask = results.input_wl_mask
                    loss = results.loss
                    pred_loss = results.pred_loss
                    output_amp = results.output_amp
                    latents = results.latents
                    results.clear()

                    figs, axes = zip(
                        *self._plot_comparison(
                            dt,
                            stage,
                            input_mask,
                            input_sn_mask,
                            input_spec_mask,
                            input_wl_mask,
                            loss,
                            pred_loss,
                            output_amp,
                            savepath=savepath,
                            fig=figs,
                            ax=axes,
                            save=False,
                            force=True,
                            plot_base=False,
                        ),
                        strict=True,
                    )

                for i, fig in enumerate(figs):
                    ax = axes[i]
                    if fig is not None:
                        fig = Plotter.save(
                            fig,
                            savepath
                            / (
                                "comparison."
                                + (
                                    self.analysis.plot_comparison[i]
                                    if isinstance(self.analysis.plot_comparison, list)
                                    else self.analysis.plot_comparison
                                ).ext
                            ),
                        )
                    Plotter.close(fig, ax)

    @override
    def _is_cleaned(self, *args: Any, **kwargs: Any) -> bool:
        base_path = self.paths.results / self.model_name
        profile_path = base_path / "latest_logs"
        if profile_path.exists():
            self.log.debug(f"{self.name} is not cleaned as {profile_path} exists")
            return False
        return True

    @override
    def _clean(self, *args: Any, **kwargs: Any) -> None:
        base_path = self.paths.results / self.model_name
        profile_path = base_path / "latest_logs"
        if profile_path.exists():
            self.log.warning(f"Removing {profile_path}!")
            shutil.rmtree(profile_path)

    @override
    def _clear(
        self,
        *args: "Any",
        setup: bool = False,
        run: bool = False,
        save: bool = False,
        load: bool = False,
        result: bool = False,
        analyse: bool = False,
        **kwargs: "Any",
    ) -> None:
        if setup:
            self.clear_attributes(self.setup_attributes)

        if run:
            self.clear_attributes(self.run_attributes)

        if save:
            self.clear_attributes(self.save_attributes)

        if load:
            self.clear_attributes(self.load_attributes)

        if result:
            self.clear_attributes("results")

        if analyse:
            self.analysis = self.options.analysis or PAEStepAnalysis()

    # === Instance Methods ===

    def setup_data_masks(self) -> None:
        for mask_type in ["train_", "test_", "val_", ""]:
            data: LazySNPAEData = getattr(self, f"{mask_type}data")
            input_redshift = data.redshift
            input_phase = data.phase
            input_wavelength = data.wavelength
            input_mask = data.mask.astype(bool)
            data.clear()

            min_redshift: float = getattr(self, f"min_{mask_type}redshift")
            max_redshift: float = getattr(self, f"max_{mask_type}redshift")
            redshift_mask = (
                (input_redshift >= min_redshift) & (input_redshift <= max_redshift)
            )[:, 0:1, 0:1]
            # Mask out SNe outside the redshift range
            sn_mask = redshift_mask

            min_phase: float = getattr(self, f"min_{mask_type}phase")
            max_phase: float = getattr(self, f"max_{mask_type}phase")
            phase_mask = ((input_phase >= min_phase) & (input_phase <= max_phase))[
                ..., 0:1
            ]
            # Mask out spectra outside the phase range
            spec_mask = phase_mask

            min_wavelength: float = getattr(self, f"min_{mask_type}wavelength")
            max_wavelength: float = getattr(self, f"max_{mask_type}wavelength")
            wavelength_mask = (input_wavelength >= min_wavelength) & (
                input_wavelength <= max_wavelength
            )
            # Mask out wavelengths outside the wavelength range
            wl_mask = wavelength_mask

            setattr(self, f"{mask_type}mask", input_mask)
            setattr(self, f"{mask_type}sn_mask", sn_mask)
            setattr(self, f"{mask_type}spec_mask", spec_mask)
            setattr(self, f"{mask_type}wl_mask", wl_mask)


class PAEStep(Model[PAEStepConfig, PAE]):
    id: "ClassVar[str]" = "pae"
    model_backend: "ClassVar[dict[str, Callable[[], type[PAEModel]]]]" = {
        "TensorFlow": lambda: importlib.import_module(".tf", __package__).TFPAEModel,
    }

    def __init__(self, config: "PAEStepConfig") -> None:
        super().__init__(config)

        self.bases: dict[str, dict[str, Any]] = {}
        self.plots: dict[str, dict[str, Any]] = {}

    def _plot_comparison(
        self,
        variant: PAE,
        dt: str,
        stage: PAEStage,
        input_mask: "npt.NDArray[np.bool_]",
        input_sn_mask: "npt.NDArray[np.bool_]",
        input_spec_mask: "npt.NDArray[np.bool_]",
        input_wl_mask: "npt.NDArray[np.bool_]",
        loss: "npt.NDArray[np.float64]",
        pred_loss: "npt.NDArray[np.float64]",
        output_amp: "npt.NDArray[np.float64]",
    ) -> None:
        if variant.analysis.plot_comparison is not None:
            for opts in variant.analysis.plot_comparison:
                o = opts.model_copy(deep=True)
                o.name = "comparison"
                self.log.debug(f"Plotting {o.name}")
                o.plot_kwargs = {
                    "label": f"{variant.name}\n(loss: {loss:.2E})\n(pred_loss: {pred_loss:.2E})",
                    "title": f"{self.name} {stage.name} {o.name}",
                }

                name = f"{PREFIX_SUBSET[dt]}/{stage.stage}/{o.name}.{o.ext}"
                self.plots[name] = self.plots.get(
                    name, {"fig": None, "ax": None, "base": True}
                )
                fig = self.plots[name]["fig"]
                ax = self.plots[name]["ax"]
                o.plot_base = self.plots[name]["base"]

                data = getattr(variant, f"{dt}data")
                (
                    wl,
                    amplitude,
                    sigma,
                    _sn_name,
                    _time,
                    mask,
                    _sn_mask,
                    _spec_mask,
                    _wl_mask,
                ) = SpectraPlotter.prep(
                    data,
                    o,
                    mask=input_mask,
                    sn_mask=input_sn_mask,
                    spec_mask=input_spec_mask,
                    wl_mask=input_wl_mask,
                )
                o.base_wl = wl
                o.base_amp = amplitude
                o.base_sigma = sigma
                o.base_mask = np.logical_not(mask)

                data.amplitude = output_amp
                data.sigma = np.zeros_like(data.sigma)

                fig, ax = SpectraPlotter.plot_comparison(
                    data,
                    o,
                    mask=input_mask,
                    sn_mask=input_sn_mask,
                    spec_mask=input_spec_mask,
                    wl_mask=input_wl_mask,
                    fig=fig,
                    ax=ax,
                    save=False,
                    force=True,
                )

                self.plots[name]["fig"] = fig
                self.plots[name]["ax"] = ax
                self.plots[name]["base"] = False

    @override
    def _analyse(
        self,
        *args: "Any",
        variants: str | list[str] | None = None,
        **kwargs: "Any",
    ) -> None:
        if variants is None:
            return
        if not isinstance(variants, list):
            variants = [variants]

        for variant_name in variants:
            variant = self.variants[variant_name]

            super()._analyse(*args, **{**kwargs, "variants": [variant_name]})

            if variant.analysis.skip:
                continue

            labels = {}
            ind = 0
            if variant.physical_latents:
                labels[0] = "ΔAᵥ"
                ind = 1
                labels[variant.n_pae_latents - 2] = "Δℳ"
                labels[variant.n_pae_latents - 1] = "Δp"
            for i in range(variant.n_z_latents):
                labels[ind] = f"z{i + 1}"
                ind += 1

            for dt in SUBSET_PREFIX.values():
                for stage in variant.run_stages:
                    results = variant.results.stages[PREFIX_SUBSET[dt]][
                        str(stage.stage)
                    ]
                    input_mask = results.input_mask
                    input_sn_mask = results.input_sn_mask
                    input_spec_mask = results.input_spec_mask
                    input_wl_mask = results.input_wl_mask
                    loss = results.loss
                    pred_loss = results.pred_loss
                    output_amp = results.output_amp
                    results.clear()
                    self._plot_comparison(
                        variant,
                        dt,
                        stage,
                        input_mask,
                        input_sn_mask,
                        input_spec_mask,
                        input_wl_mask,
                        loss,
                        pred_loss,
                        output_amp,
                    )

    @override
    @callback
    def analyse(self, *args: "Any", **kwargs: "Any") -> None:
        super().analyse(*args, **kwargs)
        if len(self.variants) > 1 and (
            not all(variant.analysis.skip for variant in self.variants.values())
        ):
            for name, opts in self.plots.items():
                savepath = self.paths.plots / name
                savepath.parent.mkdir(parents=True, exist_ok=True)
                if savepath.exists():
                    continue
                self.log.debug(f"Plotting {name}")
                fig = opts["fig"]
                ax = opts["ax"]
                fig = Plotter.save(fig, savepath)
                Plotter.close(fig, ax)


PAEStep.register_step(PAE)
