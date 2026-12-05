"""The spectral masking and covariance normalisation follow fixed rules.

The references below are written out independently of the code under test:

* masking is checked draw for draw: the random priorities the model drew are captured and
  the slot rule is applied to the same draw;
* the covariance loss is checked against the explicit formula (squared off-diagonal
  correlations over all off-diagonal pairs) on the latents of every stage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from supaernova.testing.fingerprints import (
    _forward,
    _packed_train_data,
    _prepped,
    _subset_inputs,
)

pytestmark = pytest.mark.fingerprint


class _Spy:
    """Delegates to a `tf.random.Generator`, recording every `uniform` draw."""

    def __init__(self, gen: Any) -> None:
        self._gen = gen
        self.draws: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._gen, name)

    def uniform(self, shape: Any, *args: Any, **kwargs: Any) -> Any:
        out = self._gen.uniform(shape, *args, **kwargs)
        self.draws.append(np.asarray(out))
        return out


def _load_models(step: Any):
    for stage in step.run_stages:
        model = step.model.__class__(step)
        savepath = step.paths.results / step.model_name / f"{stage.stage}_{stage.fname}"
        stage.prev_stage = None
        model.stage = stage
        model.load_checkpoint(savepath, reset_weights=False)
        yield stage, model


def _reference_keep(priorities: np.ndarray, n_real: np.ndarray) -> np.ndarray:
    """Mask `n_real` slots, picked by priority over *all* slots (padding included).

    Slot `i` is masked if its rank in the ascending priority order is below `n_real`.
    """
    rank = np.argsort(np.argsort(priorities, axis=1), axis=1)
    return rank >= n_real[:, None]


def _reference_cov(latents: np.ndarray, kept: np.ndarray, penalty: float) -> float:
    """Sum of squared off-diagonal correlations over all off-diagonal pairs."""
    eps = 1e-7  # `ks.backend.epsilon()`
    x = latents[kept].astype(np.float64)
    n = x.shape[0]
    x = x - x.mean(axis=0, keepdims=True)
    cov = x.T @ x / n
    std = np.sqrt((x * x).sum(axis=0) / n)
    std = np.where(std < eps, eps, std)
    norm = cov / np.outer(std, std)
    mask = 1.0 - np.eye(norm.shape[0])
    return penalty * float(np.sum((mask * norm) ** 2) / mask.sum())


@pytest.fixture(scope="module")
def pae_step(pipeline):
    pipeline.run.pae_step.results["PAE"]  # gather results
    step = pipeline.run.pae_step.variants["PAE"]
    # The masking check assumes every SN masks as many slots as it has real spectra
    assert step.options.mask_fraction == 1.0
    return step


def test_masking_follows_slot_rule(pae_step):
    inp = _subset_inputs(pae_step, "train_")
    packed = _packed_train_data(inp)
    mask0 = np.asarray(packed[4])
    real = mask0.any(axis=-1)  # (sn, spec)
    n_real = real.sum(axis=1)

    *_, model = (m for _, m in _load_models(pae_step))
    spy = _Spy(model.rng)
    model.rng = spy

    n_checked = 0
    n_masked_real = 0
    for seed in range(8):
        spy.draws.clear()
        mask1 = np.asarray(_prepped(model, packed, seed)[3])
        draws = [d for d in spy.draws if d.shape == real.shape]
        assert draws, "no [sn, spec] priority draw was captured"
        priorities = draws[-1]
        keep = _reference_keep(priorities, n_real)
        expected = real & keep
        got = mask1.any(axis=-1)
        np.testing.assert_array_equal(got, expected, err_msg=f"seed {seed}")
        n_checked += int(real.sum())
        n_masked_real += int((real & ~keep).sum())

    # The rule is not vacuous: it drops real spectra (but not a fixed share)
    assert n_masked_real > 0
    assert n_masked_real < n_checked


def test_cov_loss_matches_reference(pae_step):
    inp = _subset_inputs(pae_step, "train_")
    kept = np.asarray(inp["sn_mask"])[:, 0, 0].astype(bool)
    penalty = pae_step.options.loss_covariance_penalty

    n_cmp = 0
    for stage, model in _load_models(pae_step):
        latents, _ = _forward(model, inp)
        got = float(np.asarray(model.get_loss("loss_cov")))
        want = _reference_cov(np.asarray(latents)[:, 0, :], kept, penalty)
        np.testing.assert_allclose(
            got, want, rtol=2e-3, atol=1e-6, err_msg=f"stage {stage.stage}"
        )
        n_cmp += 1
    assert n_cmp > 1
