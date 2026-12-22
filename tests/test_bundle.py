"""A model file stands in for the PAE and NFlow steps.

The full synthetic pipeline's PAE and flow are exported, and Sim and Posterior rerun from the
file alone: they must give exactly the full pipeline's results. Then the file is used on data
it wasn't trained on, and on inputs it must refuse.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import synthetic

pytestmark = pytest.mark.fingerprint


def _prepare(
    steps: dict[str, Any], root: Path, out: Path, *, force: bool = True
) -> Any:
    from supaernova.supaernova import prepare_config
    from supaernova.testing.plugin import run_pipeline

    run = prepare_config(steps, base_path=root, out_path=out, force=force)
    run_pipeline(run, None)
    return run


def _bundled(config: dict[str, Any]) -> dict[str, Any]:
    """Point a sim or posterior config at the bundle rather than the PAE and NFlow."""
    for step in config.values():
        step["base"] |= {"pae": "Bundle", "nflow": "Bundle"}
    return config


def _bundle_config(**options: Any) -> dict[str, Any]:
    return {"bundle": {"name": "BundleStep", "base": {"name": "Bundle", **options}}}


@pytest.fixture(scope="module")
def model_file(pipeline, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Exported by adding a bundle to the training config, which loads the trained models."""
    out = pipeline.out
    run = _prepare(
        {
            **synthetic.data_config(pipeline.root),
            **synthetic.pae_config(),
            **synthetic.nflow_config(),
            **_bundle_config(data="Data", pae="PAE", nflow="NFlow"),
        },
        pipeline.root,
        out,
        force=False,
    )
    path = run.bundle_step.variants["Bundle"].out_model
    assert path.is_file()
    return path


@pytest.fixture(scope="module")
def from_file(pipeline, model_file: Path, tmp_path_factory: pytest.TempPathFactory):
    """Data -> Sim -> Posterior, with the models read from the file."""
    return _prepare(
        {
            **synthetic.data_config(pipeline.root),
            **_bundle_config(path=str(model_file)),
            **_bundled(synthetic.sim_config()),
            **_bundled(synthetic.posterior_config()),
        },
        pipeline.root,
        tmp_path_factory.mktemp("from_file"),
    )


def test_model_file_holds_no_per_sn_data(model_file: Path) -> None:
    with np.load(model_file, allow_pickle=False) as io:
        keys = [key for key in io.files if "/" not in key]
    assert sorted(keys) == [
        "meta",
        "physical_latent_stats",
        "recon_error",
        "recon_error_centers",
        "sigma_ref",
        "u_latent_bounds_test",
        "u_latent_bounds_train",
        "wavelength",
    ]


@pytest.mark.parametrize(
    "name", ["SimData", "PhotSim", "OnlyPhotSim", "PhotSampledSim"]
)
def test_sim_matches_full_pipeline(pipeline, from_file, name: str) -> None:
    for filename in ("data.npz", "truth.npz"):
        full, loaded = (
            np.load(
                run.sim_step.variants[name].paths.results / filename, allow_pickle=True
            )
            for run in (pipeline.run, from_file)
        )
        assert full.files == loaded.files
        for key in full.files:
            np.testing.assert_array_equal(full[key], loaded[key], err_msg=key)


@pytest.mark.parametrize(
    "name",
    [
        "Posterior",
        "SimPosterior",
        "PhotPosterior",
        "PhotSimPosterior",
        "OnlyPhotSimPosterior",
        "RealPhotPosterior",
        "PhotSampledSimPosterior",
    ],
)
def test_posterior_matches_full_pipeline(pipeline, from_file, name: str) -> None:
    full = pipeline.run.posterior_step.results[name]
    loaded = from_file.posterior_step.results[name]
    assert full.keys() == loaded.keys()
    for subset, by_seed in full.items():
        for seed, result in by_seed.items():
            for stage in ("map", "hmc"):
                expected = getattr(result, stage)
                actual = getattr(loaded[subset][seed], stage)
                for field in type(expected).model_fields:
                    if field == "name":
                        continue
                    np.testing.assert_array_equal(
                        getattr(expected, field),
                        getattr(actual, field),
                        err_msg=f"{name} {subset} {stage}.{field}",
                    )


# --- Data the model wasn't trained on -------------------------------------------------
def _new_user_run(
    model_file: Path, root: Path, n_spec: list[int], monkeypatch: pytest.MonkeyPatch
) -> Any:
    """Fit every SN of a fresh data set, none of them held out for testing."""
    monkeypatch.setattr(synthetic, "N_SPEC", n_spec)
    synthetic.write_raw_inputs(root)
    data = synthetic.data_config(root, train_frac=1.0)
    del data["data"]["base"]["data_splits"]
    data["data"]["variant"] = []
    posterior = _bundled(
        synthetic.posterior_config(test_subset=False, train_subset=True)
    )
    posterior["posterior"]["variant"] = []
    return _prepare(
        {**data, **_bundle_config(path=str(model_file)), **posterior},
        root,
        root / "out",
    )


def _log_prob_at_zero(run: Any) -> np.ndarray:
    from supaernova._tf import tf

    step = run.posterior_step.variants["Posterior"]
    run.posterior_step.results["Posterior"]  # sets up `step.model`
    model = step.model.__class__(step, "train", step.seed)
    model.load_checkpoint(
        step.paths.results / model.name / "train" / str(step.seed),
        load_map=True,
        load_hmc=True,
    )
    n_sn, n_par = (int(d) for d in model.hmc.samples.shape[-2:])
    zeros = tf.zeros((1, n_sn, n_par))
    return np.asarray(model.unnormalized_posterior_log_prob(zeros))[0]


def test_new_data_with_more_epochs_than_training(
    model_file: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    # The training data had at most 14 epochs per SN; the last SN now has 20
    short, long = ([*synthetic.N_SPEC[:-1], n] for n in (synthetic.N_SPEC[-1], 20))
    with pytest.MonkeyPatch.context() as monkeypatch:
        runs = [
            _new_user_run(model_file, tmp_path_factory.mktemp(name), n, monkeypatch)
            for name, n in (("short", short), ("long", long))
        ]
    n_epochs = [
        np.load(run.data_step.variants["Data"].out_data)["amplitude"].shape[1]
        for run in runs
    ]
    assert n_epochs == [14, 20]
    log_probs = [_log_prob_at_zero(run) for run in runs]
    for run, log_prob in zip(runs, log_probs, strict=True):
        assert np.all(np.isfinite(log_prob))
        assert len(log_prob) == synthetic.N_SN
    # Padding the other SNe to more epochs mustn't change their fit
    np.testing.assert_allclose(log_probs[0][:-1], log_probs[1][:-1], rtol=1e-5)


# --- Refusals -------------------------------------------------------------------------
def _artefacts(model_file: Path) -> Any:
    from supaernova.bundle.io import load_model
    from supaernova.configs.globals import GlobalConfig
    from supaernova.logging import setup_logging

    config = GlobalConfig(verbose=False, force=False, clean=False, debug=False)
    return load_model(
        model_file,
        name="Bundle",
        log=setup_logging("test", log_path=model_file.parent, verbose=False),
        config=config,
    )


def test_refuses_incompatible_use(model_file: Path) -> None:
    artefacts = _artefacts(model_file)
    wavelength = artefacts.stats["wavelength"]

    def data(wl: np.ndarray, max_phase: float = 40) -> Any:
        return SimpleNamespace(
            min_phase=-10,
            max_phase=max_phase,
            data=SimpleNamespace(wavelength=np.tile(wl, (1, 1, 1))),
        )

    artefacts.check_data(data(wavelength))
    with pytest.raises(ValueError, match="wavelength grid"):
        artefacts.check_data(data(wavelength + 10))
    with pytest.raises(ValueError, match="wavelength grid"):
        artefacts.check_data(data(wavelength[:-1]))
    with pytest.raises(ValueError, match="max_phase"):
        artefacts.check_data(data(wavelength, max_phase=50))
    artefacts.check_band_error("propagated")
    with pytest.raises(ValueError, match="training spectra"):
        artefacts.check_band_error("measured")


@pytest.mark.parametrize(
    "options",
    [{"path": "model.npz", "pae": "PAE", "nflow": "NFlow"}, {"pae": "PAE"}, {}],
)
def test_bundle_needs_one_mode(options: dict[str, Any], tmp_path: Path) -> None:
    from supaernova.supaernova import prepare_config

    with pytest.raises(ValueError, match="Set either `path`"):
        prepare_config(_bundle_config(**options), base_path=tmp_path)
