"""Guards for the pieces that make the posterior's NUTS target compile under XLA.

Each is a bit-identical (or exactly characterised) replacement for something XLA gets wrong or runs badly on a GPU:

- the NFlow permutations: ``tfb.Permute.inverse`` uses ``tf.math.invert_permutation``, which XLA-GPU compiles
  wrongly, so the flow uses ``GatherPermute`` (a gather with a precomputed inverse index) instead;
- photometry: ``tfp.math.trapz`` (``tf.gather``, whose gradient is a scatter-add: ~8x slower than eager under XLA on a
  GPU) is replaced by slice-built quadrature weights, and ``sqrt`` of an exactly-zero argument gets a gradient of 0 (XLA
  gives 0 * inf = NaN).

These run on CPU. XLA-CPU does not show the GPU-only miscompile or slowdown, so what the tests can pin is that the
replacements are the same function and that the gradient is finite and matches eager when compiled.
"""

import numpy as np
import pytest

from supaernova._tf import tf, tfp
from supaernova.steps.nflow.tf.tf import GatherPermute, build_flow_bijectors
from supaernova.steps.pae.tf.photometry import (
    _safe_sqrt,
    _trapz_weights,
    band_kernel,
    photometry_amp,
    photometry_sigma,
)

tfb = tfp.bijectors


# --- NFlow permutation index --------------------------------------------------------------------------


@pytest.mark.parametrize("n_latents", [3, 6, 10])
@pytest.mark.parametrize("shift", [1, 2])
def test_gather_permute_is_permute_exactly(n_latents, shift):
    permutation = tf.roll(tf.range(n_latents), shift=shift, axis=0)
    probe = tf.random.stateless_normal([7, n_latents], seed=[3, 4])
    ours, theirs = GatherPermute(permutation), tfb.Permute(permutation)
    assert isinstance(ours, tfb.Permute)
    np.testing.assert_array_equal(ours.forward(probe).numpy(), theirs.forward(probe).numpy())
    np.testing.assert_array_equal(ours.inverse(probe).numpy(), theirs.inverse(probe).numpy())
    compiled = tf.function(ours.inverse, jit_compile=True)
    np.testing.assert_array_equal(compiled(probe).numpy(), theirs.inverse(probe).numpy())


@pytest.mark.parametrize("n_layers", [1, 3, 12])
def test_flow_chain_uses_gather_permutes(n_layers):
    flow, permute = build_flow_bijectors(
        4, n_layers, 4, tf.nn.relu, mean=tf.zeros(4), std=tf.ones(4)
    )
    kinds = [b for b in flow.bijectors if isinstance(b, tfb.Permute)]
    assert len(kinds) == n_layers - 1
    assert all(isinstance(b, GatherPermute) for b in kinds + list(permute.bijectors))


# --- photometry: trapezoid and sqrt ------------------------------------------------------------------


def test_trapz_weights_are_tfp_trapz():
    rng = np.random.default_rng(0)
    y = tf.constant(rng.normal(size=(2, 3, 4, 50)).astype(np.float32))
    x = tf.constant(
        np.cumsum(rng.uniform(1, 3, size=(2, 3, 4, 50)), axis=-1).astype(np.float32)
    )
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(y)
        ours = tf.reduce_sum(_trapz_weights(x) * y, axis=-1)
        theirs = tfp.math.trapz(y, x, axis=-1)
    np.testing.assert_allclose(ours.numpy(), theirs.numpy(), rtol=1e-5)
    np.testing.assert_allclose(
        tape.gradient(ours, y).numpy(), tape.gradient(theirs, y).numpy(), rtol=1e-5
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
            kernel = band_kernel(inputs[0], inputs[3])
            amp = photometry_amp(amplitude, kernel, *inputs[4:])
            sig = photometry_sigma(sigma, kernel, *inputs[4:])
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
