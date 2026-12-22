# Copyright 2025 Patrick Armstrong
from pathlib import Path
from typing import Any, ClassVar, override

from pydantic import Field, model_validator

from supaernova.configs.steps import StepAnalysis, StepConfig, StepResult
from supaernova.configs.steps.data import DataStepConfig
from supaernova.configs.steps.nflow import NFlowStepConfig
from supaernova.configs.steps.pae import PAEStepConfig
from supaernova.configs.steps.variants import VariantConfig
from supaernova.utils import resolve_path


class BundleStepResult(StepResult):
    # The variant the artefacts came from, which `pae` and `nflow` must agree on
    bundle_name: str
    artefacts: Any


class BundleConfig(StepConfig):
    """Either load a model file (`path`), or export one from `pae` and `nflow`."""

    path: Path | None = None
    # --- Export ---
    data: str | int = 0
    pae: str | int | None = None
    nflow: str | int | None = None
    analysis: StepAnalysis | None = None

    @model_validator(mode="after")
    def _validate_mode(self) -> "BundleConfig":
        exports = self.pae is not None and self.nflow is not None
        partial = (self.pae is None) != (self.nflow is None)
        if partial or exports == (self.path is not None):
            self._raise(
                "Set either `path`, to load a model file, or both `pae` and `nflow`, "
                "to export one"
            )
        if self.path is not None:
            self.path = resolve_path(self.path, relative_path=self.paths.base)
            if not self.path.is_file():
                self._raise(f"Model file `path` {self.path} does not exist")
        return self


class BundleStepConfig(VariantConfig):
    id: ClassVar[str] = "bundle"

    base: BundleConfig
    variants: list[BundleConfig] | None = Field(None, validation_alias="variant")

    @override
    def get_required_steps(self) -> list[str]:
        # Loading a model file needs nothing else
        if all(variant.path is not None for variant in self.variants or []):
            return []
        return [DataStepConfig.id, PAEStepConfig.id, NFlowStepConfig.id]


BundleStepConfig.register_step(BundleConfig)
PAEStepConfig.register_proxy(BundleStepConfig)
NFlowStepConfig.register_proxy(BundleStepConfig)
