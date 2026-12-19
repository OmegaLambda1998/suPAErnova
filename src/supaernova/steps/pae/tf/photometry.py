from supaernova._tf import tf

# These functions are deliberately plain Python, not `tf.function`s. A nested `tf.function` becomes a
# `PartitionedCall` inside an XLA cluster, and TensorFlow's constant analysis cannot tell which inputs an
# output of a call depends on, so when the backward pass needs a value out of the forward call (a shape)
# it marks *every* input of the call as a compile-time constant, including the decoder amplitudes. XLA
# keys its compilation cache on the values of such arguments, so every position NUTS visited was a cache
# miss and a fresh compile. Called inside a `tf.function` they are traced into its graph; the eager
# callers (data, sim, posterior setup) run once, where op-by-op execution costs little.
#
# A band is a linear functional of the spectrum, ``band = sum_w k_w A_w``, with one fixed kernel ``k``
# per filter. Its independent per-pixel uncertainty then propagates as ``sum_w k_w**2 sigma_w**2``.
# Both are one contraction over the wavelength axis, so no per-filter copy of the pixels is made.


def _safe_sqrt(x: tf.Tensor) -> tf.Tensor:
    """`tf.sqrt` whose gradient is 0, not 0 * inf = NaN, where the argument is exactly 0.

    The forward values are identical for x >= 0. TF's `SqrtGrad` kernel already returns 0
    for a zero output and zero incoming gradient, but XLA computes `dy * 0.5 / y` and gives
    NaN, so every gradient through the masked (all-zero) bins of the photometric
    uncertainty was non-finite under XLA.
    """
    positive = x > 0
    return tf.where(
        positive, tf.sqrt(tf.where(positive, x, tf.ones_like(x))), tf.zeros_like(x)
    )


def _trapz_weights(wavelength: tf.Tensor) -> tf.Tensor:
    """Per-point quadrature weights of the trapezoidal rule along the last axis.

    trapz(f, x) = sum_i weights_i * f_i. Slices, not `tf.gather`: the gradient of a gather
    is a scatter-add, far slower than slicing under XLA on a GPU.
    """
    dx = wavelength[..., 1:] - wavelength[..., :-1]
    edge = tf.zeros_like(wavelength[..., :1])
    return 0.5 * (tf.concat([dx, edge], axis=-1) + tf.concat([edge, dx], axis=-1))


def band_kernel(wavelength: tf.Tensor, throughput: tf.Tensor) -> tf.Tensor:
    """Weights ``k`` with ``band = sum_w k_w amplitude_w``: the photon-weighted mean through each filter.

    ``k = w T lambda / sum(w T lambda)``, with the trapezoid weights ``w``. A filter with no
    throughput gets an all-zero kernel, so it carries no band.

    Args:
        wavelength: ``(..., n_wl)``.
        throughput: ``(..., n_wl, n_filters)``, real filters only (no spectrum slot).

    Returns:
        ``(..., n_wl, n_filters)``.
    """
    wavelength = tf.cast(tf.convert_to_tensor(wavelength), tf.float32)
    throughput = tf.cast(tf.convert_to_tensor(throughput), tf.float32)
    weight = (_trapz_weights(wavelength) * wavelength)[..., None] * throughput
    return tf.math.divide_no_nan(weight, tf.reduce_sum(weight, axis=-2, keepdims=True))


def photometry_amp(
    amplitude: tf.Tensor,
    kernel: tf.Tensor,
    effective_wavelength: tf.Tensor,
    spectra_mask: tf.Tensor,
    phot_mask: tf.Tensor,
) -> tf.Tensor:
    """A spectral row keeps its spectrum. A band row holds each band's flux at its effective-wavelength bin.

    Args:
        amplitude: ``(..., n_sn, n_spec, n_wl)``, any number of leading (walker) axes.
        kernel: `band_kernel`, ``(n_sn, n_spec, n_wl, n_filters)``.
        effective_wavelength: Same shape, one-hot at each kept band's bin.
        spectra_mask: ``(n_sn, n_spec, 1)``. 1 on spectral rows.
        phot_mask: ``(n_sn, n_spec, 1)``. 1 on photometric rows.

    Returns:
        ``(..., n_sn, n_spec, n_wl)``.
    """
    amplitude, effective_wavelength, spectra_mask, phot_mask = (
        tf.cast(tf.convert_to_tensor(x), tf.float32)
        for x in (amplitude, effective_wavelength, spectra_mask, phot_mask)
    )
    band = tf.einsum("...w,...wf->...f", amplitude, kernel)
    at_bins = tf.einsum("...f,...wf->...w", band, effective_wavelength)
    return spectra_mask * amplitude + phot_mask * at_bins


def photometry_sigma(
    sigma: tf.Tensor,
    kernel: tf.Tensor,
    effective_wavelength: tf.Tensor,
    spectra_mask: tf.Tensor,
    phot_mask: tf.Tensor,
) -> tf.Tensor:
    """`photometry_amp` for an independent per-pixel σ: variances add through the kernel squared.

    A band's variance is ``sum_w k_w**2 sigma_w**2``. Two bands on one bin add their variances.
    Spectral rows return `sigma` itself (not ``sqrt(sigma**2)``, which can move the last bit).
    Arguments and shapes as `photometry_amp`, with `sigma` in place of the amplitude.
    """
    sigma, effective_wavelength, spectra_mask, phot_mask = (
        tf.cast(tf.convert_to_tensor(x), tf.float32)
        for x in (sigma, effective_wavelength, spectra_mask, phot_mask)
    )
    variance = tf.square(sigma)
    band_variance = tf.einsum("...w,...wf->...f", variance, tf.square(kernel))
    at_bins = tf.einsum("...f,...wf->...w", band_variance, effective_wavelength)
    return spectra_mask * sigma + phot_mask * _safe_sqrt(at_bins)
