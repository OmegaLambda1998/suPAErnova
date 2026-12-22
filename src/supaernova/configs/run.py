# Copyright 2025 Patrick Armstrong
from functools import cached_property
from time import time

from pydantic import computed_field, model_validator

from supaernova.configs.steps.variants import VariantConfig
from supaernova.steps import Step
from supaernova.steps.bundle import BundleStep
from supaernova.steps.data import DataStep
from supaernova.steps.nflow import NFlowStep
from supaernova.steps.pae import PAEStep
from supaernova.steps.posterior import PosteriorStep
from supaernova.steps.sim import SimStep

from .input import InputConfig
from .steps import StepConfig
from .steps.bundle import BundleStepConfig
from .steps.data import DataStepConfig
from .steps.nflow import NFlowStepConfig
from .steps.pae import PAEStepConfig
from .steps.posterior import PosteriorStepConfig
from .steps.sim import SimStepConfig


class RunConfig(InputConfig):
    # === Class Variables ===
    # === Class Methods ===
    # === Field Variables ===
    # --- Required ---
    # --- Optional ---
    # Configs
    data: DataStepConfig | None = None
    pae: PAEStepConfig | None = None
    nflow: NFlowStepConfig | None = None
    bundle: BundleStepConfig | None = None
    sim: SimStepConfig | None = None
    posterior: PosteriorStepConfig | None = None

    @computed_field
    @cached_property
    def step_configs(self) -> list[VariantConfig]:
        return [
            step_config
            for step_config in [
                self.data,
                self.pae,
                self.nflow,
                self.bundle,
                self.sim,
                self.posterior,
            ]
            if step_config is not None
        ]

    # Steps
    data_step: DataStep | None = None
    pae_step: PAEStep | None = None
    nflow_step: NFlowStep | None = None
    bundle_step: BundleStep | None = None
    sim_step: SimStep | None = None
    posterior_step: PosteriorStep | None = None

    @computed_field
    @cached_property
    def steps(self) -> list[Step]:
        return [Step.steps[step.id](step) for step in self.step_configs]

    # === Model Validators ===
    # --- Before ---
    # --- After ---
    @model_validator(mode="after")
    def _validate_steps(self):
        if len(self.step_configs) == 0:
            err = f"No steps have been defined! Please specify at least one of {list(Step.steps.keys())}"
            self._raise(err)

        for step_config in self.step_configs:
            for required_step in step_config.get_required_steps():
                sources = self._sources(required_step, "")
                if not sources:
                    err = f"{step_config.id} requires that {required_step} is run first, but {required_step} has not been defined!"
                    self._raise(err)
                step_variants = [v for source in sources for v in source.variants]
                variants = step_config.variants
                for i, variant in enumerate(variants):
                    if not hasattr(variant, required_step):
                        setattr(variant, required_step, i)
                    ind = getattr(variant, required_step)
                    if isinstance(ind, str) and ind not in [
                        v.name for v in step_variants
                    ]:
                        err = f"{step_config.id} requires a {required_step}.{ind} variant, but only {[f'{required_step}.{v.name}' for v in step_variants]} variants have been defined!"
                        self._raise(err)
                    if isinstance(ind, int) and len(step_variants) <= ind:
                        err = f"{step_config.id}.{variant.name} requires that at least {ind + 1} {required_step} variants exist, but only {len(step_variants)} variants have been defined!"
                        self._raise(err)
        return self

    # === Field Validators ===
    # --- Before ---
    # --- After ---
    # === Instance Methods ===
    def _sources(self, step_name: str, suffix: str) -> list:
        """The configs (`suffix = ""`) or steps (`"_step"`) providing `step_name`.

        The step itself, then any proxies which stand in for it.
        """
        ids = [step_name, *(p.id for p in StepConfig.proxies.get(step_name, []))]
        sources = [getattr(self, i + suffix) for i in ids]
        return [source for source in sources if source is not None]

    def requirements(self, required_steps: list[str]) -> dict[str, Step]:
        steps = {}
        for required_step in required_steps:
            sources = self._sources(required_step, "_step")
            if not sources:
                err = f"{required_step} has not yet run"
                self._raise(err)
            step = getattr(self, required_step + "_step")
            if step is not None:
                config = getattr(self, required_step)
                steps = {**self.requirements(config.get_required_steps()), **steps}
            steps.update({source.id: source for source in sources})
        return steps

    def run(self) -> None:
        for step in self.steps:
            if not step.skip:
                self.log.info(f"Executing {step.name}")
                start_time = time()
                args = []
                kwargs = self.requirements(step.options.get_required_steps())
                step.analyse(*args, **kwargs)
                setattr(self, step.id + "_step", step)
                step.clear(*args, **kwargs)
                end_time = time()
                exec_time = end_time - start_time
                unit = "s"
                t = 60
                if exec_time > t:
                    exec_time /= t
                    unit = "m"
                if exec_time > t:
                    exec_time /= t
                    unit = "h"
                self.log.info(f"{step.name} took {exec_time:.2f}{unit}")

    # === Static Methods ===
