from supaernova._tf import tf

# These functions are deliberately plain Python, not `tf.function`s. A nested `tf.function` becomes a
# `PartitionedCall` inside an XLA cluster, and TensorFlow's constant analysis cannot tell which inputs an
# output of a call depends on, so when the backward pass needs a value out of the forward call (a shape)
# it marks *every* input of the call as a compile-time constant, including the decoder amplitudes. XLA
# keys its compilation cache on the values of such arguments, so every position NUTS visited was a cache
# miss and a fresh compile. Called inside a `tf.function` they are traced into its graph; the eager
# callers (data, sim, posterior setup) run once, where op-by-op execution costs little.


def _trapz(y: tf.Tensor, x: tf.Tensor) -> tf.Tensor:
    """Trapezoidal rule along axis -2, written with slices.

    Identical arithmetic to `tfp.math.trapz(y, x, axis=-2)`, which takes the shifted
    views with `tf.gather`: the gradient of that is a scatter-add, which is far slower
    than slicing under XLA on a GPU.
    """
    return 0.5 * tf.reduce_sum(
        (y[..., 1:, :] + y[..., :-1, :]) * (x[..., 1:, :] - x[..., :-1, :]), axis=-2
    )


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
    """Per-point quadrature weights of the trapezoidal rule along the wavelength axis (-2).

    trapz(f, x) = sum_i weights_i * f_i, so propagating independent per-point
    variance through the integral requires weights_i**2 (Var[c*X] = c**2 *
    Var[X]) applied to each squared term, not a second unweighted trapz call
    over the already-squared integrand (which reapplies weights_i once more,
    diluting the result by an extra, wavelength-spacing-dependent factor).

    Returns:
        The trapezoidal rule's per-point quadrature weights, same shape as `wavelength`.
    """
    dx = wavelength[..., 1:, :] - wavelength[..., :-1, :]
    return (
        tf.concat(
            [
                dx[..., :1, :],
                dx[..., :-1, :] + dx[..., 1:, :],
                dx[..., -1:, :],
            ],
            axis=-2,
        )
        * 0.5
    )


def photometry_amplitude_setup(
    wavelength: tf.Tensor,
    throughput: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor]:
    wavelength = tf.cast(wavelength, tf.float32)
    throughput = tf.cast(throughput, tf.float32)
    # (n_sn, n_spec, 1, n_filters)
    denom = _trapz(throughput * wavelength, wavelength)[..., None, :]
    amp_mask = tf.cast(
        tf.where(denom == 0, tf.zeros_like(denom), tf.ones_like(denom)), tf.bool
    )
    denom = tf.where(denom == 0, tf.ones_like(denom), denom)

    return denom, amp_mask


def photometry_amplitude(
    wavelength: tf.Tensor,
    amplitude: tf.Tensor,
    throughput: tf.Tensor,
    effective_wavelength: tf.Tensor,
    spec_mask: tf.Tensor,
    phot_mask: tf.Tensor,
    cached: tuple[tf.Tensor, tf.Tensor] | None = None,
) -> tf.Tensor:

    if cached is None:
        denom, amp_mask = photometry_amplitude_setup(wavelength, throughput)
    else:
        denom, amp_mask = cached

    # (n_sn, n_spec, 1, n_filters)
    numer = _trapz(amplitude * throughput * wavelength, wavelength)[..., None, :]

    # (n_sn, n_spec, n_wl, n_filters)
    phot_amp = numer / denom
    phot_amp = tf.where(amp_mask, phot_amp, tf.zeros_like(phot_amp))

    # (n_sn, n_spec, n_wl, n_filters)
    phot_amp = spec_mask * amplitude + phot_mask * effective_wavelength * phot_amp

    # (n_sn, n_spec, n_wl)
    phot_amp = tf.reduce_sum(phot_amp, axis=-1)

    return phot_amp


def photometry_sigma_setup(
    wavelength: tf.Tensor,
    throughput: tf.Tensor,
    cached_amp: tuple[tf.Tensor, tf.Tensor] | None = None,
) -> tuple[tf.Tensor, tf.Tensor]:
    # phot_amp is a weighted mean with weight w = throughput * wavelength, so
    # the variance of that mean is sum(w_i^2 sigma_i^2) / sum(w_i)^2 - the
    # denominator is the *square of the amplitude's denom*, not a separate
    # integral of the squared weight (which would instead give a weighted
    # average of sigma^2 that never shrinks with more integrated pixels).
    if cached_amp is None:
        denom, amp_mask = photometry_amplitude_setup(wavelength, throughput)
    else:
        denom, amp_mask = cached_amp
    denom_sigma = denom**2
    sigma_mask = amp_mask

    return denom_sigma, sigma_mask


def photometry_sigma(
    wavelength: tf.Tensor,
    sigma: tf.Tensor,
    throughput: tf.Tensor,
    effective_wavelength: tf.Tensor,
    spec_mask: tf.Tensor,
    phot_mask: tf.Tensor,
    cached_amp: tuple[tf.Tensor, tf.Tensor] | None = None,
    cached: tuple[tf.Tensor, tf.Tensor] | None = None,
) -> tf.Tensor:

    if cached is None:
        denom_sigma, sigma_mask = photometry_sigma_setup(
            wavelength, throughput, cached_amp
        )
    else:
        denom_sigma, sigma_mask = cached

    # Variance propagation through the filter integration.
    # phot_amp is `sum_i c_i * amp_i * w_i / denom` for trapezoidal weights
    # c_i, so its variance is `sum_i c_i**2 * sigma_i**2 * w_i**2 / denom**2`.
    # A plain trapz() call on the squared integrand would apply c_i again
    # (not c_i**2), so the quadrature weights are squared explicitly here.
    # (n_sn, n_spec, 1, n_filters)
    numer_sigma = tf.reduce_sum(
        tf.square(_trapz_weights(wavelength) * sigma * throughput * wavelength),
        axis=-2,
    )[..., None, :]

    # (n_sn, n_spec, 1, n_filters)
    # A filter with no throughput carries no band
    phot_sigma = _safe_sqrt(numer_sigma / denom_sigma)
    phot_sigma = tf.where(sigma_mask, phot_sigma, tf.zeros_like(phot_sigma))

    # Put the uncertainty only at the effective wavelength bin,
    # matching the phot_amp construction
    # (n_sn, n_spec, n_wl, n_filters)
    phot_sigma = _safe_sqrt(
        tf.square(spec_mask * sigma)
        + tf.square(phot_mask * effective_wavelength * phot_sigma)
    )

    # Same reduction as phot_amp
    # (n_sn, n_spec, n_wl)
    phot_sigma = _safe_sqrt(tf.reduce_sum(tf.square(phot_sigma), axis=-1))

    return phot_sigma


def photometry_amp(
    wavelength: tf.Tensor,
    amplitude: tf.Tensor,
    throughput: tf.Tensor,
    effective_wavelength: tf.Tensor,
    spec_mask: tf.Tensor,
    phot_mask: tf.Tensor,
    cached_amp: tuple[tf.Tensor, tf.Tensor] | None = None,
) -> tf.Tensor:
    """The amplitude half of `photometry`, with the filter arrays left un-repeated.

    Every filter-shaped input broadcasts against the leading (walker) axes of
    `amplitude`, so callers need not repeat them once per walker. Values and gradients
    are bit-identical to `photometry`'s amplitude.

    Args:
        wavelength: ``(n_sn, n_spec, n_wl)``.
        amplitude: ``(..., n_sn, n_spec, n_wl)``, with any number of leading axes.
        throughput: ``(n_sn, n_spec, n_wl, n_filters)``.
        effective_wavelength: ``(n_sn, n_spec, n_wl, n_filters)``.
        spec_mask: ``(n_sn, n_spec, 1)``. 1 on spectral rows.
        phot_mask: ``(n_sn, n_spec, 1)``. 1 on photometric rows.
        cached_amp: Optional cached `(denom, mask)` from `photometry_amplitude_setup`.

    Returns:
        The amplitude, ``(..., n_sn, n_spec, n_wl)``.
    """
    wavelength = tf.cast(tf.convert_to_tensor(wavelength), dtype=tf.float32)
    amplitude = tf.cast(tf.convert_to_tensor(amplitude), dtype=tf.float32)
    throughput = tf.cast(tf.convert_to_tensor(throughput), dtype=tf.float32)
    effective_wavelength = tf.cast(
        tf.convert_to_tensor(effective_wavelength), dtype=tf.float32
    )
    blank_mask = tf.zeros_like(throughput)[..., :1, :-1]
    spec_mask = tf.cast(tf.convert_to_tensor(spec_mask), dtype=tf.float32)[..., None]
    phot_mask = tf.cast(tf.convert_to_tensor(phot_mask), dtype=tf.float32)[..., None]
    spec_mask = tf.concat((blank_mask, spec_mask), axis=-1)
    phot_mask = tf.repeat(phot_mask, throughput.shape[-1] - 1, axis=-1)
    phot_mask = tf.concat((phot_mask, blank_mask[..., :1]), axis=-1)
    wavelength = tf.repeat(wavelength[..., None], throughput.shape[-1], axis=-1)
    return photometry_amplitude(
        wavelength,
        amplitude[..., None],
        throughput,
        effective_wavelength,
        spec_mask,
        phot_mask,
        cached_amp,
    )


def photometry(
    wavelength: tf.Tensor,
    amplitude: tf.Tensor,
    sigma: tf.Tensor,
    throughput: tf.Tensor,
    effective_wavelength: tf.Tensor,
    spec_mask: tf.Tensor | None = None,
    phot_mask: tf.Tensor | None = None,
    cached_amp: tuple[tf.Tensor, tf.Tensor] | None = None,
    cached_sigma: tuple[tf.Tensor, tf.Tensor] | None = None,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Integrate spectroscopy through filters to produce pseudo-photometry.

    Args:
        wavelength: Tensor of shape (n_sn, n_spec, n_wl). The wavelength grid in Angstroms.
        amplitude: Tensor of shape (n_sn, n_spec, n_wl). The amplitude of each realisation of each spectrum of each SN.
        sigma: Tensor of shape (n_sn, n_spec, n_wl). The uncertainty in the amplitude, treated as independent per-pixel noise.
        throughput: Tensor of shape (n_sn, n_spec, n_wl, n_filters). The filter throughput curves to integrate over.
        effective_wavelength: Tensor of shape (n_sn, n_spec, n_wl, n_filters). Should be equal to 1 at the effective wavelength of a given filter, and 0 otherwise.
        spec_mask: Tensor of shape (n_sn, n_spec, n_wl, n_filters). Should be 1 when the original spectra should be included in the final amplitude, or 0 otherwise. Defaults to all ones (i.e. keep original spectra everywhere)
        phot_mask: Tensor of shape (n_sn, n_spec, n_wl, n_filters). Should be 1 when photometry should be included in the final amplitude, or 0 otherwise. Defaults to all ones (i.e. keep original spectra everywhere)
        cached_amp: Optional cached `(denom, mask)` from `photometry_amplitude_setup`.
        cached_sigma: Optional cached `(denom_sigma, mask)` from `photometry_sigma_setup`.

    Returns:
        The amplitude and sigma with photometry calculated.
    """
    wavelength = tf.cast(tf.convert_to_tensor(wavelength), dtype=tf.float32)
    amplitude = tf.cast(tf.convert_to_tensor(amplitude), dtype=tf.float32)
    sigma = tf.cast(tf.convert_to_tensor(sigma), dtype=tf.float32)
    throughput = tf.cast(tf.convert_to_tensor(throughput), dtype=tf.float32)
    effective_wavelength = tf.cast(
        tf.convert_to_tensor(effective_wavelength), dtype=tf.float32
    )
    if spec_mask is None:
        spec_mask = tf.ones_like(amplitude)
    blank_mask = tf.zeros_like(throughput)[..., :1, :-1]
    spec_mask = tf.cast(tf.convert_to_tensor(spec_mask), dtype=tf.float32)[..., None]
    if throughput.shape[-1] > 1:
        spec_mask = tf.concat((blank_mask, spec_mask), axis=-1)
    if phot_mask is None:
        phot_mask = tf.ones_like(amplitude)
    if throughput.shape[-1] == 1:
        phot_mask = tf.zeros_like(spec_mask)
    else:
        phot_mask = tf.cast(tf.convert_to_tensor(phot_mask), dtype=tf.float32)[
            ..., None
        ]
        phot_mask = tf.repeat(phot_mask, throughput.shape[-1] - 1, axis=-1)
        phot_mask = tf.concat((phot_mask, blank_mask[..., :1]), axis=-1)
    wavelength = tf.repeat(wavelength[..., None], throughput.shape[-1], axis=-1)
    amplitude = amplitude[..., None]
    sigma = sigma[..., None]

    phot_amp = photometry_amplitude(
        wavelength,
        amplitude,
        throughput,
        effective_wavelength,
        spec_mask,
        phot_mask,
        cached_amp,
    )

    phot_sigma = photometry_sigma(
        wavelength,
        sigma,
        throughput,
        effective_wavelength,
        spec_mask,
        phot_mask,
        cached_amp,
        cached_sigma,
    )

    return phot_amp, phot_sigma
