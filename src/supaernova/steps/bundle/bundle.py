# Copyright 2025 Patrick Armstrong
from typing import TYPE_CHECKING, Any, ClassVar, override

from supaernova.bundle.artefacts import LiveArtefacts
from supaernova.bundle.io import load_model, save_model
from supaernova.configs.steps import StepAnalysis
from supaernova.configs.steps.bundle import (
    BundleConfig,
    BundleStepConfig,
    BundleStepResult,
)
from supaernova.steps import Step
from supaernova.steps.nflow import NFlowStep
from supaernova.steps.pae import PAEStep
from supaernova.steps.variants import Variant

if TYPE_CHECKING:
    from pathlib import Path

    from supaernova.configs.steps.data import DataStepResult
    from supaernova.configs.steps.nflow import NFlowStepResult
    from supaernova.configs.steps.pae import PAEStepResult


class Bundle(Step[BundleConfig]):
    """A model file which stands in for the PAE and NFlow steps.

    Sim and Posterior always read the models from the file, so an exporting variant
    writes it (unless it exists) and then loads it.
    """

    def __init__(self, config: BundleConfig) -> None:
        super().__init__(config)
        self.out_model: Path = self.options.path or self.paths.results / "model.npz"
        self.exports: bool = self.options.path is None

        self.data: DataStepResult
        self.pae: PAEStepResult
        self.nflow: NFlowStepResult
        self.results: BundleStepResult
        self.analysis: StepAnalysis = self.options.analysis or StepAnalysis()

    @override
    def _is_setup(self, *args: "Any", **kwargs: "Any") -> bool:
        return not self.exports or self.has_attributes(["data", "pae", "nflow"])

    @override
    def _setup(
        self,
        *args: "Any",
        data: "DataStepResult | None" = None,
        pae: "PAEStepResult | None" = None,
        nflow: "NFlowStepResult | None" = None,
        **kwargs: "Any",
    ) -> None:
        if self.exports and data is not None and pae is not None and nflow is not None:
            self.data, self.pae, self.nflow = data, pae, nflow

    @override
    def _has_run(self, *args: "Any", **kwargs: "Any") -> bool:
        return self.out_model.is_file() and not (self.force and self.exports)

    @override
    def _run(self, *args: "Any", **kwargs: "Any") -> None:
        if not self.has_attributes(["data", "pae", "nflow"]):
            msg = f"{self.name} needs the data, PAE and NFlow steps to export a model"
            raise ValueError(msg)
        self.log.info(f"Exporting model file to {self.out_model}")
        save_model(self.out_model, LiveArtefacts(self.pae, self.nflow), self.data)

    @override
    def _is_saved(self, *args: "Any", **kwargs: "Any") -> bool:
        return self.out_model.is_file()

    @override
    def _save(self, *args: "Any", **kwargs: "Any") -> None:
        pass

    @override
    def _is_loaded(self, *args: "Any", **kwargs: "Any") -> bool:
        return self.has_attributes(["artefacts"])

    @override
    def _load(self, *args: "Any", **kwargs: "Any") -> None:
        self.artefacts = load_model(
            self.out_model, name=self.name, log=self.log, config=self.config
        )

    @override
    def _has_results(self, *args: "Any", **kwargs: "Any") -> bool:
        return self.has_attributes(["results"])

    @override
    def _result(self, *args: "Any", **kwargs: "Any") -> None:
        self.run(*args, **kwargs)
        self.load(*args, **kwargs)
        self.results = BundleStepResult.model_validate(
            {"bundle_name": self.name, "artefacts": self.artefacts}
        )

    @override
    def _was_analysed(self, *args: "Any", **kwargs: "Any") -> bool:
        # An export must happen even if nothing downstream uses it
        return self.has_run(*args, **kwargs)

    @override
    def _analyse(self, *args: "Any", **kwargs: "Any") -> None:
        pass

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
            self.clear_attributes(["data", "pae", "nflow"])
        if load:
            self.clear_attributes(["artefacts"])
        if result:
            self.clear_attributes(["results"])


class BundleStep(Variant[BundleStepConfig, Bundle]):
    id: ClassVar[str] = "bundle"


BundleStep.register_step(Bundle)
PAEStep.register_proxy(BundleStep)
NFlowStep.register_proxy(BundleStep)
