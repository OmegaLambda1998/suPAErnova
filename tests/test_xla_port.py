"""Guards for the pieces that make the posterior's NUTS target compile under XLA (projects/perf/FINDINGS.md, Exp 6-8).

Each is a bit-identical (or exactly characterised) replacement for something XLA gets wrong or runs badly on a GPU:

- the NFlow permutation chain: ``tfb.Permute.inverse`` uses ``tf.math.invert_permutation``, which XLA-GPU compiles
  wrongly, so ``u_to_z`` gathers with one precomputed index instead;
- ``photometry``: ``tfp.math.trapz`` (``tf.gather``, whose gradient is a scatter-add: ~8x slower than eager under XLA on a
  GPU) is written with slices, and ``sqrt`` of an exactly-zero argument gets a gradient of 0 (XLA gives 0 * inf = NaN).

These run on CPU. XLA-CPU does not show the GPU-only miscompile or slowdown, so what the tests can pin is that the
replacements are the same function and that the gradient is finite and matches eager when compiled.
"""

import numpy as np
import pytest
from supaernova._tf import tf, tfp
from supaernova.steps.nflow.tf.tf import build_flow_bijectors, permutation_gather_index
from supaernova.steps.pae.tf.photometry import (
    _safe_sqrt,
    _trapz,
    photometry,
)

tfb = tfp.bijectors


# --- NFlow permutation index --------------------------------------------------------------------------


@pytest.mark.parametrize("n_latents", [3, 6, 10])
@pytest.mark.parametrize("n_layers", [1, 2, 3, 12])
@pytest.mark.parametrize("physical", [True, False])
def test_permutation_gather_index_matches_chain(n_latents, n_layers, physical):
    _, permute = build_flow_bijectors(
        n_latents,
        n_layers,
        4,
        tf.nn.relu,
        physical_latents=physical,
        mean=tf.zeros(n_latents),
        std=tf.ones(n_latents),
    )
    index = permutation_gather_index(permute, n_latents)
    assert index is not None
    probe = tf.random.stateless_normal([7, n_latents], seed=[3, 4])
    np.testing.assert_array_equal(
        permute.inverse(probe).numpy(), tf.gather(probe, index, axis=-1).numpy()
    )


def test_permutation_gather_index_declines_foreign_chain():
    """A chain that is not made of `Permute` links must keep using the chain itself."""
    assert permutation_gather_index(tfb.Chain([tfb.Scale(2.0)]), 4) is None


# --- photometry: trapezoid and sqrt ------------------------------------------------------------------


def test_trapz_is_tfp_trapz_exactly():
    rng = np.random.default_rng(0)
    y = tf.constant(rng.normal(size=(2, 3, 4, 50, 5)).astype(np.float32))
    x = tf.constant(
        np.cumsum(rng.uniform(1, 3, size=(2, 3, 4, 50, 5)), axis=-2).astype(np.float32)
    )
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(y)
        ours = _trapz(y, x)
        theirs = tfp.math.trapz(y, x, axis=-2)
    np.testing.assert_array_equal(ours.numpy(), theirs.numpy())
    np.testing.assert_array_equal(
        tape.gradient(ours, y).numpy(), tape.gradient(theirs, y).numpy()
    )


def test_safe_sqrt_same_forward_zero_gradient_at_zero():
    x = tf.constant([0.0, 1e-30, 0.25, 1.0, 4.0])
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(x)
        ours = _safe_sqrt(x)
        theirs = tf.sqrt(x)
    np.testing.assert_array_equal(ours.numpy(), theirs.numpy())
    gradient = tape.gradient(ours, x).numpy()
    assert np.isfinite(gradient).all()
    assert gradient[0] == 0.0  # not 0 * inf
    np.testing.assert_array_equal(gradient[1:], tape.gradient(theirs, x).numpy()[1:])


# --- photometry end to end, compiled -----------------------------------------------------------------


def _photometry_inputs(n_walkers=3, n_sn=2, n_spec=3, n_wl=24, n_filters=3):
    """Inputs shaped as the posterior passes them: spectra channel plus filters, masked bins included."""
    rng = np.random.default_rng(1)
    f32 = lambda a: tf.constant(np.asarray(a, dtype=np.float32))
    wavelength = np.broadcast_to(
        np.linspace(3300, 8600, n_wl), (n_walkers, n_sn, n_spec, n_wl)
    )
    amplitude = rng.normal(size=wavelength.shape)
    sigma = rng.uniform(0.05, 0.2, size=wavelength.shape)
    throughput = rng.uniform(size=(*wavelength.shape, n_filters))
    throughput[..., -1] = 0.0  # one empty band, as in the data
    effective = np.zeros_like(throughput)
    for f in range(n_filters - 1):
        effective[..., (f + 1) * n_wl // n_filters, f] = 1.0
    # Per-spectrum masks, (walker, sn, spec, 1), as the posterior passes them: some rows photometry-only
    spec_mask = (rng.uniform(size=(*wavelength.shape[:-1], 1)) > 0.3).astype(np.float32)
    phot_mask = (rng.uniform(size=(*wavelength.shape[:-1], 1)) > 0.3).astype(np.float32)
    return [
        f32(a)
        for a in (
            wavelength,
            amplitude,
            sigma,
            throughput,
            effective,
            spec_mask,
            phot_mask,
        )
    ]


def _traced_run(inputs, *, jit):
    @tf.function(jit_compile=jit)
    def run(amplitude, sigma):
        with tf.GradientTape() as tape:
            tape.watch([amplitude, sigma])
            amp, sig = photometry(
                inputs[0],
                amplitude,
                sigma,
                inputs[3],
                inputs[4],
                inputs[5],
                inputs[6],
            )
            loss = tf.reduce_sum(amp) + tf.reduce_sum(sig)
        return loss, tape.gradient(loss, [amplitude, sigma])

    return run


def _loss_and_gradients(inputs, *, jit):
    run = _traced_run(inputs, jit=jit)
    loss, (d_amp, d_sigma) = run(inputs[1], inputs[2])
    return loss.numpy(), d_amp.numpy(), d_sigma.numpy()


def test_photometry_gradients_finite_and_match_eager_under_xla():
    inputs = _photometry_inputs()
    eager = _loss_and_gradients(inputs, jit=False)
    compiled = _loss_and_gradients(inputs, jit=True)
    for e, c, name in zip(eager, compiled, ("loss", "d/d amplitude", "d/d sigma")):
        assert np.isfinite(e).all(), f"eager {name} not finite"
        assert np.isfinite(c).all(), f"XLA {name} not finite (sqrt of an exact zero?)"
        np.testing.assert_allclose(c, e, rtol=1e-4, atol=1e-5, err_msg=name)


def _call_ops(inputs):
    run = _traced_run(inputs, jit=True)
    graph = run.get_concrete_function(inputs[1], inputs[2]).graph
    return [op.type for op in graph.get_operations() if "PartitionedCall" in op.type]


def test_photometry_leaves_no_nested_call_in_the_graph():
    # A nested tf.function is a PartitionedCall inside the XLA cluster; TF's constant analysis then
    # marks every input of the call (the decoder amplitudes) as a compile-time constant, XLA keys its
    # compilation cache on their values, and every new NUTS position recompiles (~7-17 s, ~1.2 GB).
    assert not _call_ops(_photometry_inputs()), (
        "photometry became a nested tf.function call"
    )
