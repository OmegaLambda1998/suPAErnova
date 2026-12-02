# Copyright 2025 Patrick Armstrong
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from supaernova._tf import tf, tfb, tfd

if TYPE_CHECKING:
    from numpy import typing as npt

    from supaernova.configs.steps.data import LazySNPAEData
    from supaernova.configs.steps.posterior import PosteriorMAPStage
    from supaernova.steps.nflow.tf import TFNFlowModel
    from supaernova.steps.pae.tf import TFPAEModel
    from supaernova.steps.posterior import TFPosteriorModel


class MultivariateGeneralisedNormalDiag(tfd.Distribution):
    def __init__(
        self,
        loc,
        scale_diag,
        power,
        validate_args=False,
        name="MultivariateGeneralisedNormalDiag",
    ) -> None:
        """Multivariate generalised normal with diagonal scale.
        loc: [event_dims] tensor
        scale_diag: scalar or [event_dims] tensor
        power: scalar or [event_dims] tensor.
        """
        self.loc = tf.convert_to_tensor(loc, dtype=tf.float32)
        self.power = tf.convert_to_tensor(power, dtype=tf.float32)
        self.scale_diag = tf.convert_to_tensor(
            MultivariateGeneralisedNormalDiag.gn_scale(scale_diag, self.power),
            dtype=tf.float32,
        )
        self.event_dims = tf.shape(self.loc)[0]

        super().__init__(
            dtype=tf.float32,
            reparameterization_type=tfd.FULLY_REPARAMETERIZED,
            validate_args=validate_args,
            allow_nan_stats=False,
            name=name,
        )

        # Each dimension is independent, but we do not wrap with Independent here
        self.components = tfd.GeneralizedNormal(
            loc=self.loc, scale=self.scale_diag, power=self.power
        )

    @staticmethod
    def gn_scale(std, power):
        """Convert desired stddev → GeneralizedNormal scale.

        Ensures Var = std^2 for any power p.
        """
        std = tf.convert_to_tensor(std, tf.float32)
        power = tf.convert_to_tensor(power, tf.float32)

        return std * tf.exp(
            0.5 * (tf.math.lgamma(1.0 / power) - tf.math.lgamma(3.0 / power))
        )

    def _event_shape_tensor(self):
        return tf.convert_to_tensor([self.event_dims], dtype=tf.int32)

    def _event_shape(self):
        return tf.TensorShape([self.event_dims])

    def _batch_shape_tensor(self):
        return tf.constant([], dtype=tf.int32)

    def _batch_shape(self):
        return tf.TensorShape([])

    def _log_prob(self, x):
        # Sum log_probs over dimensions for multivariate event
        return tf.reduce_sum(self.components.log_prob(x), axis=-1)

    def _sample_n(self, n, seed=None):
        # Sample shape [n, event_dims]
        return self.components.sample(n, seed=seed)


class PosteriorMapValue(tf.Module):
    map_keys: ClassVar[set[str]] = {"original", "initial", "current", "best"}

    def __init__(self, initial: tf.Tensor) -> None:
        self.original: tf.Variable = tf.Variable(tf.identity(initial))
        self.initial: tf.Variable = tf.Variable(tf.identity(initial))
        self.current: tf.Variable = tf.Variable(tf.identity(initial))
        self.best: tf.Variable = tf.Variable(tf.identity(initial))

    def __setattr__(self, key: str, val: Any) -> None:
        if key in self.map_keys:
            val = tf.identity(val)
            if hasattr(self, key):
                getattr(self, key).assign(val)
                return
            val = tf.Variable(val)
        super().__setattr__(key, val)


class PosteriorMap(tf.Module):
    def __init__(
        self,
        config: "TFPosteriorModel",
    ) -> None:
        self.n_chains = 1
        self.random_initial_positions: bool = config.options.random_initial_positions
        self.data: LazySNPAEData = config.data
        self.data_time: npt.NDArray[np.float64] = config.data.time
        self.data_amplitude: npt.NDArray[np.float64] = config.data.amplitude
        self.data_sigma: npt.NDArray[np.float64] = config.data.sigma

        self.data_mask: npt.NDArray[np.bool_] = config.data_mask
        self.sn_mask: npt.NDArray[np.bool_] = config.sn_mask
        self.spec_mask: npt.NDArray[np.bool_] = config.spec_mask
        self.wl_mask: npt.NDArray[np.bool_] = config.wl_mask

        # The encoder mean-pools over every unmasked row, so rows which are neither
        # a spectrum nor photometry (e.g. epochs dropped by a sim's `spec_cadence`,
        # whose amplitude is 0) would drag the initial latents towards nonsense.
        # Encode from spectra only, falling back to photometry for SNe without any.
        spectra_mask = np.asarray(config.data_spectra_mask, dtype=bool)
        observed_mask = spectra_mask | np.asarray(config.data_phot_mask, dtype=bool)
        encoder_mask = np.asarray(self.data_mask, dtype=bool) & spectra_mask
        has_spectra = np.any(encoder_mask, axis=(-2, -1), keepdims=True)
        self.encoder_mask: npt.NDArray[np.bool_] = np.where(
            has_spectra,
            encoder_mask,
            np.asarray(self.data_mask, dtype=bool) & observed_mask,
        )

        self.sn_dim = config.sn_dim
        self.spec_dim = config.spec_dim
        self.wl_dim = config.wl_dim

        # Equivalent to `self.name = ...` but avoids tf / ks from tracking self.name
        self.nflow: TFNFlowModel
        vars(self)["nflow"] = config.nflow
        self.n_u_latents = self.nflow.n_u_latents
        self.n_flow_latents = self.nflow.n_flow_latents
        self.n_pos = self.n_u_latents

        self.pae: TFPAEModel
        vars(self)["pae"] = config.pae
        self.n_z_latents = self.pae.n_z_latents
        self.n_pae_latents = self.pae.n_pae_latents

        # === Training ===
        self.chain_min = tf.Variable(
            tf.zeros((self.n_chains, self.sn_dim), dtype=tf.int32)
        )
        self.converged = tf.Variable(
            tf.zeros((self.n_chains, self.sn_dim), dtype=tf.bool)
        )
        self.failed = tf.Variable(tf.ones((self.n_chains, self.sn_dim), dtype=tf.bool))
        self.improved = tf.Variable(
            tf.zeros((self.n_chains, self.sn_dim), dtype=tf.bool)
        )
        self.num_evaluations = tf.Variable(tf.constant(0), dtype=tf.int32)
        self.num_chain_evaluations = tf.Variable(tf.constant(0), dtype=tf.int32)
        self.negative_log_prior = tf.Variable(
            np.inf * tf.ones((self.n_chains, self.sn_dim), dtype=tf.float32)
        )
        self.negative_log_like = tf.Variable(
            np.inf * tf.ones((self.n_chains, self.sn_dim), dtype=tf.float32)
        )
        self.negative_log_prob = tf.Variable(
            np.inf * tf.ones((self.n_chains, self.sn_dim), dtype=tf.float32)
        )

        # === Priors ===
        self.generalised_u_latents: float = config.generalised_u_latents
        self.u_min, self.u_max = config.u_latent_bounds
        self.use_u_delta_av_prior: bool = config.options.u_delta_av_prior
        self.u_delta_av_min: float = config.options.u_delta_av_min or self.u_min
        self.u_delta_av_max: float = config.options.u_delta_av_max or self.u_max
        self.u_delta_av_start: float = config.options.u_delta_av_start
        self.u_delta_av_end: float = config.options.u_delta_av_end
        self.u_delta_av_mean: float = config.options.u_delta_av_mean
        self.u_delta_av_std: float = config.options.u_delta_av_std
        self.u_delta_av_prior: tfd.Distribution = tfd.Normal(
            loc=self.u_delta_av_mean, scale=self.u_delta_av_std
        )
        if self.generalised_u_latents >= 2:
            self.u_delta_av_prior = tfd.GeneralizedNormal(
                loc=self.u_delta_av_mean,
                scale=self.u_delta_av_std,
                power=self.generalised_u_latents,
            )

        self.u_delta_av_transform: tfb.Bijector = tfb.Identity()
        if np.isfinite(self.u_delta_av_min) and np.isfinite(self.u_delta_av_max):
            self.u_delta_av_transform = tfb.SoftClip(
                low=self.u_delta_av_min, high=self.u_delta_av_max, hinge_softness=10.0
            )
        if self.nflow.physical_latents:
            self.n_pos += 1

        self.use_u_latents_prior: bool = config.options.u_latents_prior
        self.u_latents_min: float = config.options.u_latents_min or self.u_min
        self.u_latents_max: float = config.options.u_latents_max or self.u_max
        self.u_latents_mean: float = config.options.u_latents_mean
        self.u_latents_std: float = config.options.u_latents_std
        self.u_latents_prior: tfd.Distribution = tfd.MultivariateNormalDiag(
            loc=self.u_latents_mean * tf.ones(self.n_u_latents),
            scale_diag=self.u_latents_std * tf.ones(self.n_u_latents),
        )
        if self.generalised_u_latents >= 2:
            self.u_latents_prior = MultivariateGeneralisedNormalDiag(
                loc=self.u_latents_mean * tf.ones(self.n_u_latents),
                scale_diag=self.u_latents_std * tf.ones(self.n_u_latents),
                power=self.generalised_u_latents * tf.ones(self.n_u_latents),
            )

        self.u_latents_transform: tfb.Bijector = tfb.Identity()
        if np.all(np.isfinite(self.u_latents_min)) and np.all(
            np.isfinite(self.u_latents_max)
        ):
            self.u_latents_transform = tfb.SoftClip(
                low=self.u_latents_min, high=self.u_latents_max, hinge_softness=10.0
            )

        self.delta_av_start: float = config.options.delta_av_start
        self.delta_av_end: float = config.options.delta_av_end
        self.delta_av_mean: float = config.options.delta_av_mean
        self.delta_av_std: float = config.options.delta_av_std
        self.delta_av_prior: tfd.Distribution = tfd.Normal(
            loc=self.delta_av_mean, scale=self.delta_av_std
        )

        self.use_delta_m_prior: bool = config.options.delta_m_prior
        self.train_delta_m: bool = config.options.train_delta_m
        self.delta_m_min: float = config.options.delta_m_min or -np.inf
        self.delta_m_max: float = config.options.delta_m_max or np.inf
        self.delta_m_start: float = config.options.delta_m_start
        self.delta_m_end: float = config.options.delta_m_end
        self.delta_m_mean: float = config.options.delta_m_mean
        self.delta_m_std: float = config.options.delta_m_std
        self.delta_m_prior: tfd.Distribution = tfd.Normal(
            loc=self.delta_m_mean, scale=self.delta_m_std
        )
        self.delta_m_transform: tfb.Bijector = tfb.Identity()
        if np.isfinite(self.delta_m_min) and np.isfinite(self.delta_m_max):
            self.delta_m_transform = tfb.SoftClip(
                low=self.delta_m_min, high=self.delta_m_max, hinge_softness=10.0
            )
        if self.train_delta_m:
            self.n_pos += 1

        min_phase = config.min_phase
        max_phase = config.max_phase
        phase_to_time = lambda phase: (phase - min_phase) / (max_phase - min_phase)

        self.use_delta_p_prior: bool = config.options.delta_p_prior
        self.train_delta_p: bool = config.options.train_delta_p
        self.delta_p_min: float = config.options.delta_p_min or -np.inf
        self.delta_p_max: float = config.options.delta_p_max or np.inf
        self.delta_p_start: float = config.options.delta_p_start
        self.delta_p_end: float = config.options.delta_p_end
        self.delta_p_mean: float = config.options.delta_p_mean
        self.delta_p_std: float = config.options.delta_p_std

        self.delta_p_std = phase_to_time(self.delta_p_std + min_phase)

        self.delta_p_prior: tfd.Distribution = tfd.Normal(
            loc=self.delta_p_mean, scale=self.delta_p_std
        )
        self.delta_p_transform: tfb.Bijector = tfb.Identity()
        if np.isfinite(self.delta_p_min) and np.isfinite(self.delta_p_max):
            self.delta_p_transform = tfb.SoftClip(
                low=self.delta_p_min, high=self.delta_p_max, hinge_softness=10.0
            )
        if self.train_delta_p:
            self.n_pos += 1

        self.use_bias_prior: bool = config.options.bias_prior
        self.train_bias: bool = config.options.train_bias
        self.bias_min: float = config.options.bias_min or -np.inf
        self.bias_max: float = config.options.bias_max or np.inf
        self.bias_start: float = config.options.bias_start
        self.bias_end: float = config.options.bias_end
        self.bias_mean: float = config.options.bias_mean
        self.bias_std: float = config.options.bias_std
        self.bias_prior: tfd.Distribution = tfd.Normal(
            loc=self.bias_mean, scale=self.bias_std
        )
        self.bias_transform: tfb.Bijector = tfb.Identity()
        if np.isfinite(self.bias_min) and np.isfinite(self.bias_max):
            self.bias_transform = tfb.SoftClip(
                low=self.bias_min, high=self.bias_max, hinge_softness=10.0
            )
        if self.train_bias:
            self.n_pos += 1

        self.u_delta_av: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, 1))
        )
        self.u_latents: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, self.n_u_latents))
        )
        self.z_latents: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, self.n_z_latents))
        )

        self.delta_av: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, 1))
        )
        self.delta_m: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, 1))
        )
        self.delta_p: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, 1))
        )

        self.bias: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, 1))
        )
        self.position: PosteriorMapValue = PosteriorMapValue(
            np.inf * tf.ones((self.n_chains, self.sn_dim, self.n_pos))
        )

        self.labels: list[str] = []
        if self.train_delta_m:
            self.labels.append("Δℳ")
        if self.train_delta_p:
            self.labels.append("Δp")
        if self.train_bias:
            self.labels.append("Bias")
        if self.nflow.physical_latents:
            self.labels.append("μΔAᵥ")
        for i in range(self.n_u_latents):
            self.labels.append(f"μ{i}")

        # === Whitening ===
        # HMC can sample whitened coordinates y instead of the unconstrained
        # coordinates u, with u = loc + S y and S Sᵀ ≈ the per-SN posterior
        # covariance (a dense per-SN mass matrix). The stage sits innermost in
        # `constrain` / `unconstrain`: x = bijectors(loc + S y), y = S⁻¹(u - loc).
        #
        # State is kept in the `full=True` layout (ΔM, Δp, bias, μΔAᵥ, μ-latents),
        # with an identity block for every parameter the sampler does not move,
        # so the fixed values `get_position` inserts pass through unchanged.
        # `sampler_idx` picks the sampled rows/columns for non-full calls.
        #
        # The tensors are Variables so the traced target reads them on every call
        # (they change between MAP, HMC and the covariance re-whitening), and are
        # held in `vars()` so checkpoints do not track them. `whitening_active`
        # is a plain flag flipped only outside traced code; while it is False
        # `constrain` / `unconstrain` are exactly as before.
        self.n_full = 4 + self.n_u_latents
        sampler_idx = []
        if self.train_delta_m:
            sampler_idx.append(0)
        if self.train_delta_p:
            sampler_idx.append(1)
        if self.train_bias:
            sampler_idx.append(2)
        if self.nflow.physical_latents:
            sampler_idx.append(3)
        sampler_idx.extend(range(4, self.n_full))
        assert len(sampler_idx) == self.n_pos
        # Plain array in `vars()`: tf.Module would wrap a list in a tracking wrapper
        self.sampler_idx: npt.NDArray[np.int32]
        vars(self)["sampler_idx"] = np.asarray(sampler_idx, dtype=np.int32)

        self.whitening_active: bool = False
        vars(self)["whiten_loc"] = tf.Variable(
            tf.zeros((1, self.n_full)),
            trainable=False,
            shape=tf.TensorShape([None, self.n_full]),
        )
        vars(self)["whiten_scale"] = tf.Variable(
            tf.eye(self.n_full, batch_shape=[1]),
            trainable=False,
            shape=tf.TensorShape([None, self.n_full, self.n_full]),
        )
        vars(self)["whiten_inv"] = tf.Variable(
            tf.eye(self.n_full, batch_shape=[1]),
            trainable=False,
            shape=tf.TensorShape([None, self.n_full, self.n_full]),
        )

        # Whether any parameter has a (non-identity) bound transform, in which
        # case the HMC target needs the log-det Jacobian of that transform.
        self.has_bounds: bool = any(
            not isinstance(t, tfb.Identity)
            for t in (
                self.delta_m_transform,
                self.delta_p_transform,
                self.bias_transform,
                self.u_delta_av_transform,
                self.u_latents_transform,
            )
        )

    def sampler_prior_std(self) -> "npt.NDArray[np.float64]":
        """Prior scale of every sampled parameter, in sampler order.

        Used as the unit in which whitening regularises the posterior
        precision, so no direction is ever treated as wider than the prior.
        This applies even to a parameter whose prior term is switched off.
        """
        std: list[float] = []
        if self.train_delta_m:
            std.append(float(self.delta_m_std))
        if self.train_delta_p:
            std.append(float(self.delta_p_std))
        if self.train_bias:
            std.append(float(self.bias_std))
        if self.nflow.physical_latents:
            std.append(float(self.u_delta_av_std))
        std.extend([float(self.u_latents_std)] * self.n_u_latents)
        return np.asarray(std, dtype=np.float64)

    def _embed(self, loc: tf.Tensor, scale: tf.Tensor) -> tuple[tf.Tensor, ...]:
        """Place sampler-layout whitening into the full layout (identity elsewhere)."""
        eye = tf.eye(self.n_full, dtype=loc.dtype)
        sel = tf.one_hot(self.sampler_idx, self.n_full, dtype=loc.dtype, axis=0)
        # `sel` is [n_full, n_pos]: column j is the unit vector of sampler_idx[j].
        loc_full = tf.linalg.matvec(sel, loc)
        eye_p = tf.eye(len(self.sampler_idx), dtype=loc.dtype)
        scale_full = eye + tf.matmul(
            sel, tf.matmul(scale - eye_p, sel, transpose_b=True)
        )
        return loc_full, scale_full

    def set_whitening(
        self, loc: tf.Tensor, scale: tf.Tensor, inverse: tf.Tensor
    ) -> None:
        """Turn on whitening from sampler-layout tensors.

        Args:
            loc: ``[sn, n_pos]``, the unwhitened coordinates u mapped to y = 0.
            scale: ``[sn, n_pos, n_pos]``, S in u = loc + S y.
            inverse: ``[sn, n_pos, n_pos]``, S⁻¹.
        """
        dtype = self.whiten_loc.dtype
        loc = tf.cast(loc, dtype)
        loc_full, scale_full = self._embed(loc, tf.cast(scale, dtype))
        _, inverse_full = self._embed(loc, tf.cast(inverse, dtype))
        self.whiten_loc.assign(loc_full)
        self.whiten_scale.assign(scale_full)
        self.whiten_inv.assign(inverse_full)
        self.whitening_active = True

    def sampler_whitening(self) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """The current whitening in sampler layout, as ``(loc, scale, inverse)``."""
        idx = self.sampler_idx
        loc = tf.gather(self.whiten_loc, idx, axis=-1)
        scale = tf.gather(tf.gather(self.whiten_scale, idx, axis=-2), idx, axis=-1)
        inverse = tf.gather(tf.gather(self.whiten_inv, idx, axis=-2), idx, axis=-1)
        return loc, scale, inverse

    def reset_whitening(self) -> None:
        """Turn whitening off and put the identity back in the Variables."""
        self.whitening_active = False
        self.whiten_loc.assign(tf.zeros((1, self.n_full), self.whiten_loc.dtype))
        eye = tf.eye(self.n_full, batch_shape=[1], dtype=self.whiten_scale.dtype)
        self.whiten_scale.assign(eye)
        self.whiten_inv.assign(eye)

    def _whiten_forward(self, y: tf.Tensor, *, full: bool) -> tf.Tensor:
        """u = loc + S y, broadcast over any leading sample axes."""
        loc, scale = self.whiten_loc, self.whiten_scale
        if not full:
            loc = tf.gather(loc, self.sampler_idx, axis=-1)
            scale = tf.gather(
                tf.gather(scale, self.sampler_idx, axis=-2), self.sampler_idx, axis=-1
            )
        return loc + tf.linalg.matvec(scale, y)

    def _whiten_inverse(self, u: tf.Tensor, *, full: bool) -> tf.Tensor:
        """y = S⁻¹ (u - loc), broadcast over any leading sample axes."""
        loc, inverse = self.whiten_loc, self.whiten_inv
        if not full:
            loc = tf.gather(loc, self.sampler_idx, axis=-1)
            inverse = tf.gather(
                tf.gather(inverse, self.sampler_idx, axis=-2), self.sampler_idx, axis=-1
            )
        return tf.linalg.matvec(inverse, u - loc)

    def log_det_jacobian(self, position: tf.Tensor) -> tf.Tensor:
        """log|∂x/∂u| of the bound transforms of every sampled parameter.

        ``position`` is in sampler coordinates (whitened when whitening is on).
        The whitening's own log|det S| is constant per SN and is left out, so
        this is the term a sampler in the unconstrained frame needs on top of
        the physical-space log-probability. It is exactly 0 when every
        transform is the identity.

        Returns:
            ``[..., sn]``.
        """
        u = (
            self._whiten_forward(position, full=False)
            if self.whitening_active
            else position
        )
        ldj = tf.zeros(tf.shape(u)[:-1], dtype=u.dtype)
        i = 0
        if self.train_delta_m:
            ldj += self.delta_m_transform.forward_log_det_jacobian(
                u[..., i : i + 1], event_ndims=1
            )
            i += 1
        if self.train_delta_p:
            ldj += self.delta_p_transform.forward_log_det_jacobian(
                u[..., i : i + 1], event_ndims=1
            )
            i += 1
        if self.train_bias:
            ldj += self.bias_transform.forward_log_det_jacobian(
                u[..., i : i + 1], event_ndims=1
            )
            i += 1
        if self.nflow.physical_latents:
            ldj += self.u_delta_av_transform.forward_log_det_jacobian(
                u[..., i : i + 1], event_ndims=1
            )
            i += 1
        return ldj + self.u_latents_transform.forward_log_det_jacobian(
            u[..., i:], event_ndims=1
        )

    def setup(
        self,
        stage: "PosteriorMAPStage",
        chain: int,
    ) -> None:
        # === Initial Values ===
        # Generate values for all params which will serve as their initial value.
        if stage.init:
            init_all = "random" if self.random_initial_positions else "data"
            stage.init_u_delta_av = init_all
            stage.init_latents = "u_random" if init_all == "random" else "z_data"
            stage.init_delta_av = init_all
            stage.init_delta_m = init_all
            stage.init_delta_p = init_all
            stage.init_bias = init_all
        else:
            # After initialisation:
            # If we're not training a variable, don't bother generating it
            if not self.train_delta_m:
                stage.init_delta_m = "current"
            if not self.train_delta_p:
                stage.init_delta_p = "current"
            if not self.train_bias:
                stage.init_bias = "current"

            # If we're not using u_delta_av in the nflow model, don't generate it
            if not self.nflow.physical_latents:
                stage.init_u_delta_av = "current"

            if not self.pae.physical_latents:
                # If we're not using delta_av in the pae model, don't generate it
                stage.init_delta_av = "current"
                # If we're not using delta_m or delta_p in the pae model, they can't be generated from data, so set to a constant instead
                if stage.init_delta_m == "data":
                    stage.init_delta_m = "constant"
                if stage.init_delta_p == "data":
                    stage.init_delta_p = "constant"
        if stage.init_bias == "data":
            stage.init_bias = "constant"

        if stage.init_latents[0] == "u":
            # If we're generating u_latents, then u_delta_av can't be generated from data, so set it to the same generation as init_latents
            if stage.init_u_delta_av == "data":
                stage.init_u_delta_av = (
                    "random" if stage.init_latents == "u_random" else "constant"
                )
            # If we're generating u_latents, then delta_m and delta_p can't be generate from data, so set to constant instead
            if stage.init_delta_m == "data":
                stage.init_delta_m = "constant"
            if stage.init_delta_p == "data":
                stage.init_delta_p = "constant"

        # === Generating Latent Values ===

        # We are generating u_latents then transforming them to z_latents
        if stage.init_latents[0] == "u":
            if stage.init_latents == "u_random":
                u_latents = self.u_latents_prior.sample((self.n_chains, self.sn_dim))
            elif stage.init_latents == "u_constant":
                u_latents = self.u_latents_mean * tf.ones(
                    (
                        self.n_chains,
                        self.sn_dim,
                        self.n_u_latents,
                    )
                )
            # We need to generate u_delta_av
            if self.nflow.physical_latents:
                if stage.init_u_delta_av == "current":
                    u_delta_av = self.u_delta_av.current
                elif stage.init_u_delta_av == "best":
                    u_delta_av = self.u_delta_av.best
                elif stage.init_u_delta_av == "random":
                    u_delta_av = self.u_delta_av_prior.sample(
                        (
                            self.n_chains,
                            self.sn_dim,
                            1,
                        )
                    )
                elif stage.init_u_delta_av == "constant":
                    u_delta_av = self.u_delta_av_mean * tf.ones(
                        (
                            self.n_chains,
                            self.sn_dim,
                            1,
                        )
                    )
                elif stage.init_u_delta_av == "scale":
                    u_delta_av_slope = (
                        self.u_delta_av_end - self.u_delta_av_start
                    ) / stage.n_chains
                    u_delta_av_scale = (
                        self.u_delta_av_start
                        + (stage.n_chains - chain) * u_delta_av_slope
                    )
                    u_delta_av = (
                        tf.ones((self.n_chains, self.sn_dim, 1)) * u_delta_av_scale
                    )
                us = tf.concat([u_delta_av, u_latents], axis=-1)
            else:
                us = u_latents
            # Transform u_latents to z_latents
            z_latents = self.nflow.u_to_z(us, permute=True)
            if self.nflow.physical_latents:
                if stage.init_delta_av == "data":
                    delta_av = z_latents[..., 0:1]
                z_latents = z_latents[..., 1:]
        # We are generating z_latents then transforming them to u_latents
        elif stage.init_latents[0] == "z":
            if stage.init_latents == "z_data":
                # Generate z_latents directly from data
                pae_input = tf.concat((self.data_time, self.data_amplitude), axis=-1)
                z_latents = self.pae.encoder(
                    pae_input,
                    training=False,
                    mask=self.encoder_mask,
                    sn_mask=self.sn_mask,
                    spec_mask=self.spec_mask,
                    wl_mask=self.wl_mask,
                )[:, 0, :]

                z_latents = tf.repeat(
                    tf.expand_dims(z_latents, axis=0),
                    repeats=self.n_chains,
                    axis=0,
                )

                if self.pae.physical_latents:
                    if stage.init_delta_av == "data":
                        delta_av = z_latents[..., :1]
                    if stage.init_delta_m == "data":
                        delta_m = z_latents[..., -2:-1]
                    if stage.init_delta_p == "data":
                        delta_p = z_latents[..., -1:]
                    z_latents = z_latents[..., 1:-2]
                if self.nflow.physical_latents:
                    zs = tf.concat([delta_av, z_latents], axis=-1)
                else:
                    zs = z_latents
            else:
                # First generate u_latents, then transform to z_latents, finally modify the result somehow.
                if stage.init_latents == "z_random":
                    u_latents = self.u_latents_prior.sample(
                        (
                            self.n_chains,
                            self.sn_dim,
                        )
                    )
                elif stage.init_latents == "z_constant":
                    u_latents = self.u_latents_mean * tf.ones(
                        (
                            self.n_chains,
                            self.sn_dim,
                            self.n_u_latents,
                        )
                    )
                # We need to generate u_delta_av
                if self.nflow.physical_latents:
                    if stage.init_u_delta_av == "current":
                        u_delta_av = self.u_delta_av.current
                    elif stage.init_u_delta_av == "best":
                        u_delta_av = self.u_delta_av.best
                    elif stage.init_u_delta_av == "scale":
                        u_delta_av_slope = (
                            self.u_delta_av_end - self.u_delta_av_start
                        ) / stage.n_chains
                        u_delta_av_scale = (
                            self.u_delta_av_start
                            + (stage.n_chains - chain) * u_delta_av_slope
                        )
                        u_delta_av = (
                            tf.ones((self.n_chains, self.sn_dim, 1)) * u_delta_av_scale
                        )
                    elif stage.init_u_delta_av == "random" or (
                        stage.init_u_delta_av == "data"
                        and stage.init_latents == "z_random"
                    ):
                        u_delta_av = self.u_delta_av_prior.sample(
                            (
                                self.n_chains,
                                self.sn_dim,
                                1,
                            )
                        )
                    elif stage.init_u_delta_av == "constant" or (
                        stage.init_u_delta_av == "data"
                        and stage.init_latents == "z_constant"
                    ):
                        u_delta_av = self.u_delta_av_mean * tf.ones(
                            (
                                self.n_chains,
                                self.sn_dim,
                                1,
                            )
                        )
                    us = tf.concat([u_delta_av, u_latents], axis=-1)
                else:
                    us = u_latents
                # Transform u_latents to z_latents
                zs = self.nflow.u_to_z(us, permute=True)
                if self.nflow.physical_latents:
                    # We want to modify zs
                    if stage.init_delta_av == "best":
                        delta_av = self.delta_av.best
                    elif stage.init_delta_av == "scale":
                        delta_av_slope = (
                            self.delta_av_end - self.delta_av_start
                        ) / stage.n_chains
                        delta_av_scale = (
                            self.delta_av_start
                            + (stage.n_chains - chain) * delta_av_slope
                        )
                        delta_av = (
                            tf.ones((self.n_chains, self.sn_dim, 1)) * delta_av_scale
                        )
                    elif stage.init_delta_av == "random":
                        delta_av = self.delta_av_prior.sample(
                            (
                                self.n_chains,
                                self.sn_dim,
                                1,
                            )
                        )
                    elif stage.init_delta_av == "constant":
                        delta_av = self.delta_av_mean * tf.ones(
                            (
                                self.n_chains,
                                self.sn_dim,
                                1,
                            )
                        )
                    elif stage.init_delta_av == "data":
                        delta_av = zs[..., 0:1]
                    z_latents = zs[..., 1:]
                    zs = tf.concat([delta_av, z_latents], axis=-1)
                else:
                    z_latents = zs

            # After generating z_latents, transform them to u_latents
            u_latents = self.nflow.z_to_u(zs, permute=True)
            if self.nflow.physical_latents:
                if stage.init_u_delta_av == "data":
                    u_delta_av = u_latents[..., 0:1]
                u_latents = u_latents[..., 1:]

        # === Preset Values ===
        # --- Current ---
        if stage.init_u_delta_av == "current":
            u_delta_av = self.u_delta_av.current
        if stage.init_latents == "current":
            u_latents = self.u_latents.current
            z_latents = self.u_latents.current
        if stage.init_delta_av == "current":
            delta_av = self.delta_av.current
        if stage.init_delta_m == "current":
            delta_m = self.delta_m.current
        if stage.init_delta_p == "current":
            delta_p = self.delta_p.current
        if stage.init_bias == "current":
            bias = self.bias.current

        # --- Best ---
        if stage.init_u_delta_av == "best":
            u_delta_av = self.u_delta_av.best
        if stage.init_latents == "best":
            u_latents = self.u_latents.best
            z_latents = self.u_latents.best
        if stage.init_delta_av == "best":
            delta_av = self.delta_av.best
        if stage.init_delta_m == "best":
            delta_m = self.delta_m.best
        if stage.init_delta_p == "best":
            delta_p = self.delta_p.best
        if stage.init_bias == "best":
            bias = self.bias.best

        # At this point, we are certain to have generated u_latents, z_latents, u_delta_av as well as any parameters with "data" generation
        # Now we cover all the other options

        # --- delta_av ---
        # For delta_av to have been generated, it must have occured in either z_random or z_constant
        if not (
            stage.init_latents[0] == "z"
            and stage.init_latents != "z_data"
            and self.nflow.physical_latents
        ):
            if stage.init_delta_av == "scale":
                delta_av_slope = (
                    self.delta_av_end - self.delta_av_start
                ) / stage.n_chains
                delta_av_scale = (
                    self.delta_av_start + (stage.n_chains - chain) * delta_av_slope
                )
                delta_av = tf.ones((self.n_chains, self.sn_dim, 1)) * delta_av_scale
            elif stage.init_delta_av == "random":
                delta_av = self.delta_av_prior.sample((self.n_chains, self.sn_dim, 1))
            elif stage.init_delta_av == "constant":
                delta_av = self.delta_av_mean * tf.ones(
                    (
                        self.n_chains,
                        self.sn_dim,
                        1,
                    )
                )

        # --- delta_m ---
        if stage.init_delta_m == "random":
            delta_m = self.delta_m_prior.sample((self.n_chains, self.sn_dim, 1))
        elif stage.init_delta_m == "scale":
            delta_m_slope = (self.delta_m_end - self.delta_m_start) / stage.n_chains
            delta_m_scale = (
                self.delta_m_start + (stage.n_chains - chain) * delta_m_slope
            )
            delta_m = tf.zeros((self.n_chains, self.sn_dim, 1)) + delta_m_scale
        elif stage.init_delta_m == "constant":
            delta_m = self.delta_m_mean * tf.ones((self.n_chains, self.sn_dim, 1))

        # --- delta_p ---
        if stage.init_delta_p == "random":
            delta_p = self.delta_p_prior.sample((self.n_chains, self.sn_dim, 1))
        elif stage.init_delta_p == "scale":
            delta_p_slope = (self.delta_p_end - self.delta_p_start) / stage.n_chains
            delta_p_scale = (
                self.delta_p_start + (stage.n_chains - chain) * delta_p_slope
            )
            delta_p = tf.zeros((self.n_chains, self.sn_dim, 1)) + delta_p_scale
        elif stage.init_delta_p == "constant":
            delta_p = self.delta_p_mean * tf.ones((self.n_chains, self.sn_dim, 1))

        # --- bias ---
        if stage.init_bias == "random":
            bias = self.bias_prior.sample((self.n_chains, self.sn_dim, 1))
        elif stage.init_bias in {"scale", "constant"}:
            bias = self.bias_mean * tf.ones((self.n_chains, self.sn_dim, 1))

        # delta_m = tf.clip_by_value(delta_m, self.delta_m_min, self.delta_m_max)
        # delta_p = tf.clip_by_value(delta_p, self.delta_p_min, self.delta_p_max)
        # bias = tf.clip_by_value(bias, self.bias_min, self.bias_max)
        # u_delta_av = tf.clip_by_value(
        #     u_delta_av, self.u_delta_av_min, self.u_delta_av_max
        # )
        # u_latents = tf.clip_by_value(u_latents, self.u_latents_min, self.u_latents_max)

        position = []
        if self.train_delta_m:
            position.append(delta_m)
        if self.train_delta_p:
            position.append(delta_p)
        if self.train_bias:
            position.append(bias)
        if self.nflow.physical_latents:
            position.append(u_delta_av)
        position.append(u_latents)
        position = tf.concat(position, axis=-1)

        self.u_delta_av.current = u_delta_av
        self.u_latents.current = u_latents
        self.z_latents.current = z_latents
        self.delta_av.current = delta_av
        self.delta_m.current = delta_m
        self.delta_p.current = delta_p
        self.bias.current = bias
        self.position.current = position

        if stage.setup:
            self.u_delta_av.original = self.u_delta_av.current
            self.u_delta_av.initial = self.u_delta_av.current
            self.u_delta_av.best = self.u_delta_av.current

            self.u_latents.original = self.u_latents.current
            self.u_latents.initial = self.u_latents.current
            self.u_latents.best = self.u_latents.current

            self.z_latents.original = self.z_latents.current
            self.z_latents.initial = self.z_latents.current
            self.z_latents.best = self.z_latents.current

            self.delta_av.original = self.delta_av.current
            self.delta_av.initial = self.delta_av.current
            self.delta_av.best = self.delta_av.current

            self.delta_m.original = self.delta_m.current
            self.delta_m.initial = self.delta_m.current
            self.delta_m.best = self.delta_m.current

            self.delta_p.original = self.delta_p.current
            self.delta_p.initial = self.delta_p.current
            self.delta_p.best = self.delta_p.current

            self.bias.original = self.bias.current
            self.bias.initial = self.bias.current
            self.bias.best = self.bias.current

            self.position.original = self.position.current
            self.position.initial = self.position.current
            self.position.best = self.position.current

    def get_position(self, position: tf.Tensor, best: bool = False) -> tf.Tensor:
        n_chains = position.shape[0]
        n_dims = len(position.shape)

        u_delta_av = self.u_delta_av.best if best else self.u_delta_av.current
        if len(u_delta_av.shape) > n_dims:
            u_delta_av = u_delta_av[0, ...]
        if len(u_delta_av.shape) < n_dims:
            u_delta_av = u_delta_av[None, ...]
        if u_delta_av.shape[0] != n_chains:
            u_delta_av = tf.repeat(u_delta_av, repeats=n_chains, axis=0)

        delta_m = self.delta_m.best if best else self.delta_m.current
        if len(delta_m.shape) > n_dims:
            delta_m = delta_m[0, ...]
        if len(delta_m.shape) < n_dims:
            delta_m = delta_m[None, ...]
        if delta_m.shape[0] != n_chains:
            delta_m = tf.repeat(delta_m, repeats=n_chains, axis=0)

        delta_p = self.delta_p.best if best else self.delta_p.current
        if len(delta_p.shape) > n_dims:
            delta_p = delta_p[0, ...]
        if len(delta_p.shape) < n_dims:
            delta_p = delta_p[None, ...]
        if delta_p.shape[0] != n_chains:
            delta_p = tf.repeat(delta_p, repeats=n_chains, axis=0)

        bias = self.bias.best if best else self.bias.current
        if len(bias.shape) > n_dims:
            bias = bias[0, ...]
        if len(bias.shape) < n_dims:
            bias = bias[None, ...]
        if bias.shape[0] != n_chains:
            bias = tf.repeat(bias, repeats=n_chains, axis=0)

        i = 0
        if self.train_delta_m:
            delta_m = position[..., i : i + 1]
            i += 1
        if self.train_delta_p:
            delta_p = position[..., i : i + 1]
            i += 1
        if self.train_bias:
            bias = position[..., i : i + 1]
            i += 1
        if self.nflow.physical_latents:
            u_delta_av = position[..., i : i + 1]
            i += 1
        u_latents = position[..., :, i:]

        return tf.concat((delta_m, delta_p, bias, u_delta_av, u_latents), axis=-1)

    def constrain(self, position: tf.Tensor, *, full: bool = False) -> tf.Tensor:
        if self.whitening_active:
            position = self._whiten_forward(position, full=full)
        constrained = []
        i = 0
        if self.train_delta_m or full:
            delta_m = position[..., i : i + 1]
            constrained_delta_m = self.delta_m_transform.forward(delta_m)
            constrained.append(constrained_delta_m)
            i += 1
        if self.train_delta_p or full:
            delta_p = position[..., i : i + 1]
            constrained_delta_p = self.delta_p_transform.forward(delta_p)
            constrained.append(constrained_delta_p)
            i += 1
        if self.train_bias or full:
            bias = position[..., i : i + 1]
            constrained_bias = self.bias_transform.forward(bias)
            constrained.append(constrained_bias)
            i += 1
        if self.nflow.physical_latents:
            u_delta_av = position[..., i : i + 1]
            constrained_u_delta_av = self.u_delta_av_transform.forward(u_delta_av)
            constrained.append(constrained_u_delta_av)
            i += 1
        u_latents = position[..., i:]
        constrained_u_latents = self.u_latents_transform.forward(u_latents)
        constrained.append(constrained_u_latents)

        return tf.concat(constrained, axis=-1)

    def unconstrain(self, position: tf.Tensor, *, full: bool = False) -> tf.Tensor:
        unconstrained = []
        i = 0
        if self.train_delta_m or full:
            delta_m = position[..., i : i + 1]
            unconstrained_delta_m = self.delta_m_transform.inverse(delta_m)
            unconstrained.append(unconstrained_delta_m)
            i += 1
        if self.train_delta_p or full:
            delta_p = position[..., i : i + 1]
            unconstrained_delta_p = self.delta_p_transform.inverse(delta_p)
            unconstrained.append(unconstrained_delta_p)
            i += 1
        if self.train_bias or full:
            bias = position[..., i : i + 1]
            unconstrained_bias = self.bias_transform.inverse(bias)
            unconstrained.append(unconstrained_bias)
            i += 1
        if self.nflow.physical_latents:
            u_delta_av = position[..., i : i + 1]
            unconstrained_u_delta_av = self.u_delta_av_transform.inverse(u_delta_av)
            unconstrained.append(unconstrained_u_delta_av)
            i += 1
        u_latents = position[..., i:]
        unconstrained_u_latents = self.u_latents_transform.inverse(u_latents)
        unconstrained.append(unconstrained_u_latents)

        unconstrained = tf.concat(unconstrained, axis=-1)
        if self.whitening_active:
            unconstrained = self._whiten_inverse(unconstrained, full=full)
        return unconstrained

    def prior(self, position: tf.Tensor) -> tf.Tensor:
        zero_prior = tf.zeros(position.shape[:-1])
        log_prior = zero_prior

        delta_m = position[..., 0:1]
        delta_p = position[..., 1:2]
        bias = position[..., 2:3]
        u_delta_av = position[..., 3:4]
        u_latents = position[..., 4:]

        if self.use_delta_m_prior and self.train_delta_m:
            delta_m_log_prior = self.delta_m_prior.log_prob(delta_m)[..., 0]
        else:
            delta_m_log_prior = zero_prior
        log_prior += delta_m_log_prior

        if self.use_delta_p_prior and self.train_delta_p:
            delta_p_log_prior = self.delta_p_prior.log_prob(delta_p)[..., 0]
        else:
            delta_p_log_prior = zero_prior
        log_prior += delta_p_log_prior

        if self.use_bias_prior and self.train_bias:
            bias_log_prior = self.bias_prior.log_prob(bias)[..., 0]
        else:
            bias_log_prior = zero_prior
        log_prior += bias_log_prior

        if self.use_u_delta_av_prior and self.nflow.physical_latents:
            u_delta_av_log_prior = self.u_delta_av_prior.log_prob(u_delta_av)[..., 0]
        else:
            u_delta_av_log_prior = zero_prior
        log_prior += u_delta_av_log_prior

        u_latents_log_prior = self.u_latents_prior.log_prob(u_latents)
        if not self.use_u_latents_prior:
            u_latents_log_prior *= 0
        log_prior += u_latents_log_prior

        return log_prior
