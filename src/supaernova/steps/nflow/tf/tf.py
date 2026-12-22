# Copyright 2025 Patrick Armstrong
from typing import TYPE_CHECKING, cast, override

import numpy as np
from tqdm import tqdm
from tqdm.keras import TqdmCallback

from supaernova._tf import JIT_COMPILE, EarlyStopping, clear_session, ks, tf, tfb, tfd, tfp

if TYPE_CHECKING:
    from collections.abc import Callable
    from logging import Logger
    from pathlib import Path
    from typing import Any

    from numpy import typing as npt

    from supaernova.configs.steps.data import LazySNPAEData
    from supaernova.configs.steps.nflow.tf import TFNFlowConfig
    from supaernova.steps.nflow import NFlow
    from supaernova.steps.pae import TFPAEModel
    from supaernova.typing.backends.tf import LearningRateSchedule, Loss

NFLOWMODELSTEP: "NFlow"


class GatherPermute(tfb.Permute):
    """`tfb.Permute` whose inverse is a gather with a precomputed index.

    `Permute.inverse` evaluates `tf.math.invert_permutation`, which XLA-GPU compiles wrongly (it is exact on CPU).
    This is bit-identical in both directions and compiles correctly; it stays a `tfb.Permute`, so `isinstance` checks (`z_to_u_steps`) still hold. It has no variables, so checkpoints are unchanged.
    """

    def __init__(self, permutation, axis=-1, name="GatherPermute"):
        super().__init__(permutation=permutation, axis=axis, name=name)
        self._inverse_index = tf.constant(
            np.argsort(tf.get_static_value(permutation)), dtype=tf.int32
        )

    def _inverse(self, y):
        return tf.gather(y, self._inverse_index, axis=self.axis)


def build_flow_bijectors(
    n_flow_latents: int,
    n_layers: int,
    n_hidden_units: int,
    activation: "Callable[[tf.Tensor], tf.Tensor] | None",
    *,
    batch_normalisation: bool = False,
    physical_latents: bool = True,
    sas_scale: float = 1.0,
    mean: "tf.Tensor",
    std: "tf.Tensor",
) -> "tuple[tfb.Chain, tfb.Chain]":
    """Build the flow's bijector chain (u -> z) and the matching permutation chain.

    The list order is z-side first: `Chain.inverse` (z -> u) applies `bijectors[0]` first.
    `Shift(mean) o Scale(std)` (fixed training-set latent statistics) goes at the z end. With
    `physical_latents`, a learnable SinhArcsinh on the first latent (ΔAᵥ) sits between that and
    the MAF layers.
    """
    permute = tf.constant(tf.roll(tf.range(n_flow_latents), shift=1, axis=0))
    bijectors = []
    permuters = []

    bijectors.append(
        tfb.Shift(
            tf.Variable(mean, trainable=False, name="NFlowMean"),
            name="NFlowShift",
        )
    )
    bijectors.append(
        tfb.Scale(
            tf.Variable(std, trainable=False, name="NFlowStd"),
            name="NFlowScale",
        )
    )
    if physical_latents:
        # u -> z direction is Gaussian -> skewed/heavy-tailed, so skewness > 0 means a right tail.
        # Parameters are k x their trainable variable, so Adam moves them k x faster
        sas = tfb.SinhArcsinh(
            skewness=tfp.util.TransformedVariable(
                0.0, tfb.Scale(sas_scale), name="NFlowSASSkew"
            ),
            tailweight=tfp.util.TransformedVariable(
                1.0,
                tfb.Chain([tfb.Softplus(), tfb.Scale(sas_scale)]),
                name="NFlowSASTail",
            ),
            name="NFlowSinhArcsinh",
        )
        bijectors.append(
            tfb.Blockwise(
                [sas, tfb.Identity()],
                block_sizes=[1, n_flow_latents - 1],
                name="NFlowSASDeltaAv",
            )
        )

    for n in range(n_layers):
        if n > 0:
            # First permute input dimensions
            bijectors.append(
                GatherPermute(
                    permutation=permute,
                    name=f"NFlowPermute_{n}",
                )
            )
            permuters.append(
                GatherPermute(
                    permutation=permute,
                    name=f"NFlowPermute_{n}",
                )
            )

        # Then (optionally) apply batch normalisation
        if batch_normalisation:
            bijectors.append(
                tfb.BatchNormalization(
                    training=True,
                    name=f"NFlowBatchNorm_{n}",
                )
            )

        # Build an AutoregressiveNetwork
        autoregressive_network = tfb.AutoregressiveNetwork(
            params=2,
            hidden_units=[n_hidden_units, n_hidden_units],
            activation=activation,
            use_bias=True,
            name=f"NFlowARNetwork_{n}",
        )

        # Start each layer near identity by shrinking its shift/log-scale output layer
        autoregressive_network(tf.zeros((1, n_flow_latents)))  # builds the weights
        output_layer = autoregressive_network._network.layers[-1]  # noqa: SLF001
        output_layer.kernel.assign(output_layer.kernel * 0.01)

        # Finally, pass to a Masked Autoregressive Flow
        bijectors.append(
            tfb.MaskedAutoregressiveFlow(
                shift_and_log_scale_fn=autoregressive_network,
                name=f"NFlowARFlow_{n}",
            )
        )

    # Optionally apply one last batch normalisation layer
    if batch_normalisation:
        bijectors.append(
            tfb.BatchNormalization(
                training=True,
                name="NFlowBatchNorm",
            )
        )

    return (
        tfb.Chain(bijectors, name="NFlowChain"),
        tfb.Chain(permuters, name="NFlowPermute"),
    )


@ks.utils.register_keras_serializable("SuPAErnova")
class TFNFlowModel(ks.Model):
    def __init__(
        self,
        config: "NFlow",
        *args: "Any",
        **kwargs: "Any",
    ) -> None:
        super().__init__(*args, name=config.name.split()[-1], **kwargs)
        # --- Config ---
        global NFLOWMODELSTEP
        NFLOWMODELSTEP = config
        self.options: TFNFlowConfig = config.options
        self.log: Logger = config.log
        self.verbose: bool = config.config.verbose
        self.force: bool = config.config.force
        self.seed: int = config.options.seed
        self.debug: bool = config.config.debug or self.options.debug
        self.profile: bool = self.options.profile
        self.rng: tf.random.Generator = tf.random.Generator.from_seed(self.seed)
        self.set_seed()

        # Data Dimensions
        self.sn_dim = config.sn_dim
        self.spec_dim = config.spec_dim
        self.wl_dim = config.wl_dim

        self.latents: tf.Tensor
        self.cov_latents: tf.Tensor
        self.data: LazySNPAEData = config.data
        self.data_mask: npt.NDArray[np.bool_] = config.mask
        self.sn_mask: npt.NDArray[np.bool_] = config.sn_mask
        self.spec_mask: npt.NDArray[np.bool_] = config.spec_mask
        self.wl_mask: npt.NDArray[np.bool_] = config.wl_mask
        input_mask = self.data_mask & self.sn_mask & self.spec_mask & self.wl_mask
        mask_spec = tf.math.reduce_any(input_mask, axis=-1)
        mask_sn = tf.math.reduce_any(mask_spec, axis=-1, keepdims=True)
        self.mask = mask_sn

        self.train_latents: tf.Tensor
        self.train_cov_latents: tf.Tensor
        self.train_data: LazySNPAEData = config.train_data
        self.train_data_mask: npt.NDArray[np.bool_] = config.train_mask
        self.train_sn_mask: npt.NDArray[np.bool_] = config.train_sn_mask
        self.train_spec_mask: npt.NDArray[np.bool_] = config.train_spec_mask
        self.train_wl_mask: npt.NDArray[np.bool_] = config.train_wl_mask
        input_train_mask = (
            self.train_data_mask
            & self.train_sn_mask
            & self.train_spec_mask
            & self.train_wl_mask
        )
        train_mask_spec = tf.math.reduce_any(input_train_mask, axis=-1)
        train_mask_sn = tf.math.reduce_any(train_mask_spec, axis=-1, keepdims=True)
        self.train_mask = train_mask_sn

        self.test_latents: tf.Tensor
        self.test_cov_latents: tf.Tensor
        self.test_data: LazySNPAEData = config.test_data
        self.test_data_mask: npt.NDArray[np.bool_] = config.test_mask
        self.test_sn_mask: npt.NDArray[np.bool_] = config.test_sn_mask
        self.test_spec_mask: npt.NDArray[np.bool_] = config.test_spec_mask
        self.test_wl_mask: npt.NDArray[np.bool_] = config.test_wl_mask
        input_test_mask = (
            self.test_data_mask
            & self.test_sn_mask
            & self.test_spec_mask
            & self.test_wl_mask
        )
        test_mask_spec = tf.math.reduce_any(input_test_mask, axis=-1)
        test_mask_sn = tf.reduce_any(test_mask_spec, axis=-1, keepdims=True)
        self.test_mask = test_mask_sn

        self.val_latents: tf.Tensor
        self.val_cov_latents: tf.Tensor
        self.val_data: LazySNPAEData = config.val_data
        self.val_data_mask: npt.NDArray[np.bool_] = config.val_mask
        self.val_sn_mask: npt.NDArray[np.bool_] = config.val_sn_mask
        self.val_spec_mask: npt.NDArray[np.bool_] = config.val_spec_mask
        self.val_wl_mask: npt.NDArray[np.bool_] = config.val_wl_mask
        input_val_mask = (
            self.val_data_mask
            & self.val_sn_mask
            & self.val_spec_mask
            & self.val_wl_mask
        )
        val_mask_spec = tf.math.reduce_any(input_val_mask, axis=-1)
        val_mask_sn = tf.math.reduce_any(val_mask_spec, axis=-1, keepdims=True)
        self.val_mask = val_mask_sn

        # Equivalent to `self.pae = ...` but avoids tf / ks from tracking self.pae
        self.pae: TFPAEModel
        vars(self)["pae"] = config.pae
        self.pae.trainable = False
        self.pae.encoder.trainable = False
        self.pae.decoder.trainable = False

        # --- Training ---
        self.built: bool = False
        self._epoch: int = 0

        self.batch_size: int = config.batch_size
        self.save_best: bool = self.options.save_best
        self.ckpt_path: str = (
            f"{'best' if self.save_best else 'latest'}.model.checkpoint/"
        )
        self.log_path: str = f"{'best' if self.save_best else 'latest'}_logs/"
        self.patience: int | float = self.options.patience

        self.epochs: int = self.options.epochs
        self._epoch: int = 0

        # TODO: Softcode
        self.lr: float = self.options.lr
        lr_decay_steps = self.options.lr_decay_steps
        if isinstance(lr_decay_steps, float):
            lr_decay_steps = int(self.epochs * lr_decay_steps)
        self.lr_decay_steps: int = lr_decay_steps
        self.lr_decay_rate: float = self.options.lr_decay_rate

        self.loss_covariance_penalty = self.options.loss_covariance_penalty

        self.activation: Callable[[tf.Tensor], tf.Tensor] | None = (
            self.options.activation_fn
        )
        self._scheduler: type[LearningRateSchedule] = self.options.scheduler_cls
        self._optimiser: type[ks.optimizers.Optimizer] = self.options.optimiser_cls
        loss: Loss = self.options.loss_cls()
        loss.model = self
        self._loss: Loss = loss
        self._loss_terms: dict[str, tf.Tensor]
        self._val_loss_terms: dict[str, tf.Tensor]

        self.n_hidden_units: int = self.options.n_hidden_units
        self.n_layers: int = self.options.n_layers
        self.batch_normalisation: bool = self.options.batch_normalisation
        # Only include physical latents (ΔAᵥ) if the PAE includes physical latents
        self.physical_latents: bool = (
            self.options.physical_latents and self.pae.physical_latents
        )

        # self.physical_latents doesn't match options.physical_latents
        if self.physical_latents ^ self.options.physical_latents:
            self.log.warning(
                "Can't include physical latents (ΔAᵥ) in NFlow model as it wasn't included in the PAE model."
            )

        # --- Latent Dimensions ---
        self.n_u_latents: int = self.pae.n_z_latents
        self.n_physical_latents = 1 if self.physical_latents else 0
        self.n_flow_latents = self.n_u_latents + self.n_physical_latents

        # --- Layers ---
        self.permute: tfb.Chain
        self.flow: tfd.TransformedDistribution

        self._get_latents()

    @override
    def build(self, input_shape: tf.TensorShape) -> None:
        # Fixed (non-trainable) training-set statistics; restored from the checkpoint on load
        latents = tf.boolean_mask(self.train_latents, self.train_mask[:, 0])
        mean = tf.reduce_mean(latents, axis=0)
        std = tf.math.reduce_std(latents, axis=0)

        bijectors, permute = build_flow_bijectors(
            self.n_flow_latents,
            self.n_layers,
            self.n_hidden_units,
            self.activation,
            batch_normalisation=self.batch_normalisation,
            physical_latents=self.physical_latents,
            sas_scale=self.options.sinh_arcsinh_lr_scale,
            mean=mean,
            std=std,
        )
        self.permute = permute

        gaussian = tfd.MultivariateNormalDiag(
            loc=tf.zeros(self.n_flow_latents),
            scale_diag=tf.ones(self.n_flow_latents),
            name="NFlowGaussian",
        )
        self.flow = tfd.TransformedDistribution(
            distribution=gaussian,
            bijector=bijectors,
            name="NFlowFlow",
        )

    @override
    def call(
        self,
        inputs: tuple[tf.Tensor, tf.Tensor, tf.Tensor],
        training: bool | None = None,
    ) -> tf.Tensor:
        training = False if training is None else training

        # `tf.cast` (not `int`) so this also traces inside a hand-written `tf.function` loop (`_train_chunked`)
        self.set_seed(
            tf.cast(100 * (1 - self.optimizer.learning_rate / self.lr), tf.int32)
        )

        # === Unpack Inputs ===
        # `(latents, phys_latents)` is already restricted to the valid rows (`_train_chunked` masks once, outside the
        # compiled loop: the mask is fixed, and `boolean_mask` is a dynamic shape); `(…, mask)` is masked here
        latents, phys_latents = inputs[0], inputs[1]
        if len(inputs) > 2:
            latents = tf.boolean_mask(latents, inputs[-1])
            phys_latents = tf.boolean_mask(phys_latents, inputs[-1])

        if training:
            latents_std = tf.math.reduce_std(latents, axis=0)
            latents_offset = (
                self.rng.normal(tf.shape(latents))
                * latents_std
                * tf.pow(10.0, -(1 - (self.optimizer.learning_rate / self.lr)))
            )
            latents += latents_offset

        if self.physical_latents:
            u_latents = self.z_to_u(latents, permute=True)
            cov_latents = tf.concat((u_latents, phys_latents), axis=-1)

            latents_cov_norm = tfp.stats.covariance(cov_latents)
            cov_dim = tf.shape(latents_cov_norm)[0]
            cov_mask = 1.0 - tf.eye(cov_dim)
            loss_cov = tf.reduce_sum(
                tf.square(
                    cov_mask * latents_cov_norm,
                )
            ) / tf.reduce_sum(cov_mask)
        else:
            loss_cov = tf.convert_to_tensor(0, dtype=latents.dtype)
        cov_loss = loss_cov * self.loss_covariance_penalty
        log_prob = self.flow.log_prob(latents)
        # === Calculate Log Probability ===
        return log_prob - cov_loss

    def u_to_z(self, inputs: tf.Tensor, *, permute: bool = False) -> tf.Tensor:
        # If permute is True, then the incoming u_latents need to be permuted correctly
        if permute:
            inputs = self.permute.inverse(inputs)
        return self.flow.bijector.forward(inputs)

    def z_to_u(self, inputs: tf.Tensor, *, permute: bool = False) -> tf.Tensor:
        u_latents = self.flow.bijector.inverse(inputs)
        # If permute is True, then the outgoing u_latents need to be un-permuted correctly
        if permute:
            u_latents = self.permute.forward(u_latents)
        return u_latents

    def z_to_u_steps(
        self, inputs: tf.Tensor, step: int, *, permute: bool = False
    ) -> tuple[tf.Tensor, bool]:
        if step <= 0:
            return tf.convert_to_tensor(inputs, dtype=tf.float32), False
        bijectors = self.flow.bijector.bijectors
        step = max(1, step)
        shift = 0
        u_latents = inputs
        for bijector in bijectors[:step]:
            u_latents = bijector.inverse(u_latents)
            if isinstance(bijector, tfb.Permute):
                shift += 1
        # If permute is True, then the outgoing u_latents need to be un-permuted correctly
        # Reverse, permute, reverse undoes the initial permutation
        if permute:
            z_to_u_permute = tf.roll(
                tf.range(self.n_flow_latents),
                shift=-shift,
                axis=0,
            )
            u_latents = tf.reverse(
                tf.gather(tf.reverse(u_latents, axis=(-1,)), z_to_u_permute, axis=-1),
                axis=(-1,),
            )
        return u_latents, isinstance(bijectors[:step][-1], tfb.Permute)

    def _train_chunked(self, savepath: "Path | None") -> ks.callbacks.History:
        """Full-batch training with `chunk_epochs` epochs per compiled call (see `NFlowConfig.chunk_epochs`)."""
        chunk = self.options.chunk_epochs
        patience = self.patience
        if isinstance(patience, float):
            patience = int(self.epochs * patience)

        train_true = self.train_mask[:, 0]
        val_true = self.val_mask[:, 0]
        train_data = (
            tf.boolean_mask(self.train_latents, train_true),
            tf.boolean_mask(self.train_cov_latents, train_true),
        )
        val_data = (
            tf.boolean_mask(self.val_latents, val_true),
            tf.boolean_mask(self.val_cov_latents, val_true),
        )
        variables = self.trainable_variables
        self.optimizer.build(variables)

        @tf.function(jit_compile=self.options.jit_compile and JIT_COMPILE)
        def run(n: tf.Tensor) -> tf.Tensor:
            loss = tf.constant(0.0)
            for _ in tf.range(n):
                with tf.GradientTape() as tape:
                    loss = self._loss(train_true, self(train_data, training=True))
                grads = tape.gradient(loss, variables)
                self.optimizer.apply_gradients(zip(grads, variables))
            return loss

        writers = {}
        if self.profile and savepath is not None:
            log_dir = savepath.parent / self.log_path / savepath.stem
            writers = {
                k: tf.summary.create_file_writer(str(log_dir / k))
                for k in ("train", "validation")
            }

        history = ks.callbacks.History()
        history.history = {"loss": [], "val_loss": []}
        best, best_epoch, epoch = np.inf, 0, 0
        with tqdm(total=self.epochs, disable=not self.verbose) as bar:
            while epoch < self.epochs:
                n = min(chunk, self.epochs - epoch)
                loss = float(run(tf.constant(n)))
                epoch += n
                val_loss = float(self._loss(val_true, self(val_data, training=False)))
                history.history["loss"].append(loss)
                history.history["val_loss"].append(val_loss)
                for key, value in (("train", loss), ("validation", val_loss)):
                    if key in writers:
                        with writers[key].as_default():
                            tf.summary.scalar("epoch_loss", value, step=epoch - 1)
                bar.update(n)
                bar.set_postfix(loss=f"{loss:.4f}", val_loss=f"{val_loss:.4f}")
                if not np.isfinite(loss):
                    self.log.warning(f"{self.name}: NaN loss at epoch {epoch}")
                    break
                # Mirror `EarlyStopping(start_from_epoch=patience)`, to the nearest chunk
                if epoch > patience:
                    if val_loss < best:
                        best, best_epoch = val_loss, epoch
                    elif epoch - best_epoch >= patience:
                        break
        for w in writers.values():
            w.close()
        history.epochs_run = epoch  # type: ignore[attr-defined]
        return history

    def train_model(
        self,
        *,
        savepath: "Path | None" = None,
    ) -> ks.callbacks.History:
        self.build_model()

        if self.options.chunk_epochs > 0:
            if self.options.n_batches != 1:
                self.log.warning("chunk_epochs needs n_batches = 1, using Keras fit")
            else:
                return self._train_chunked(savepath)

        n_batches_per_epoch = self.data_mask.shape[0] / self.batch_size

        # === Setup Callbacks ===
        callbacks: list[ks.callbacks.Callback] = []

        # --- Backup & Restore ---
        # Backup checkpoints each epoch and restore if training got cancelled midway through
        if not self.force and savepath is not None:
            backup_dir = savepath / "backups"
            backup_callback = ks.callbacks.BackupAndRestore(
                str(backup_dir),
                save_freq=max(1, int(0.1 * self.epochs * n_batches_per_epoch)),
            )
            callbacks.append(backup_callback)

        # --- Terminate on NaN ---
        # Terminate training when a NaN loss is encountered
        callbacks.append(ks.callbacks.TerminateOnNaN())

        patience = self.patience
        if isinstance(patience, float):
            patience = int(self.epochs * patience)
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=patience,
                validation_freq=self.options.validation_freq,
                mode="min",
                start_from_epoch=patience,
            )
        )

        if self.profile and savepath is not None:
            callbacks.append(
                ks.callbacks.TensorBoard(
                    log_dir=savepath.parent / self.log_path / savepath.stem,
                    write_graph=False,
                    write_images=False,
                    write_steps_per_second=False,
                    update_freq="epoch",
                    # profile_batch=(
                    #     int(n_batches_per_epoch * self.epochs * 0.1),
                    #     int(n_batches_per_epoch * self.epochs * 0.1) + 10,
                    # ),
                    embeddings_freq=0,
                ),
            )

        # --- TQDM Progress Bar ---
        callbacks.append(
            cast(
                "ks.callbacks.Callback",
                cast(
                    "object",
                    TqdmCallback(
                        epochs=self.epochs,
                        verbose=0,
                    ),
                ),
            )
        )

        # === Prep Data ===
        _data = (self.latents, self.cov_latents)
        train_data = (self.train_latents, self.train_cov_latents, self.train_mask[:, 0])
        _test_data = (self.test_latents, self.test_cov_latents, self.test_mask[:, 0])
        val_data = (self.val_latents, self.val_cov_latents, self.val_mask[:, 0])

        # === Train ===
        self._epoch = 0
        return self.fit(
            x=train_data,
            y=self.train_mask[:, 0],
            initial_epoch=self._epoch,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=0,
            validation_data=(val_data, self.val_mask[:, 0]),
            validation_freq=self.options.validation_freq,
            shuffle=True,
        )

    def _get_latents(self) -> None:
        for dt in ["train_", "test_", "val_", ""]:
            data: LazySNPAEData = getattr(self, f"{dt}data")
            phase = tf.convert_to_tensor(data.time, dtype=tf.float32)
            amplitude = tf.convert_to_tensor(data.amplitude, dtype=tf.float32)
            data.clear()
            data_mask = getattr(self, f"{dt}data_mask")
            sn_mask = getattr(self, f"{dt}sn_mask")
            spec_mask = getattr(self, f"{dt}spec_mask")
            wl_mask = getattr(self, f"{dt}wl_mask")
            pae_inputs = tf.concat((phase, amplitude), axis=-1)
            latents = self.pae.encoder(
                pae_inputs,
                training=False,
                mask=data_mask,
                sn_mask=sn_mask,
                spec_mask=spec_mask,
                wl_mask=wl_mask,
            )

            cov_latents = latents[:, 0, -2:]

            # Get the first n_z_latents + 1 latents
            # If there are no physical pae latents, this is all latents
            # If there are physical pae latents, this includes ΔAᵥ
            latents = latents[:, 0, : self.pae.n_z_latents + 1]
            # If there are physical pae latents, and we don't want to include them, remove the first element (ΔAᵥ)
            if self.pae.physical_latents and (not self.physical_latents):
                latents = latents[:, 1:]
            setattr(self, f"{dt}latents", latents)
            setattr(self, f"{dt}cov_latents", cov_latents)

    def build_model(self) -> None:
        if not self.built:
            # Initial weights come from the global stream, so seed it per model: otherwise a model's
            # initialisation depends on how many models were built earlier in the process
            ks.utils.set_random_seed(self.seed)
            self.build(self.train_latents.shape)

            schedule = ks.optimizers.schedules.ExponentialDecay(
                self.lr, self.lr_decay_steps, self.lr_decay_rate
            )
            optimiser = self._optimiser(
                learning_rate=schedule,
                beta_1=0.85,
                beta_2=0.999,
                amsgrad=True,
                clipnorm=3,
            )

            loss = self._loss
            self.compile(
                optimizer=optimiser,
                loss=loss,
                run_eagerly=self.debug,
                jit_compile=self.options.jit_compile and JIT_COMPILE,
            )

            self.built = True

        train_data = (self.train_latents, self.train_cov_latents, self.train_mask[:, 0])
        self(train_data)
        if self.debug:
            self.log.debug("Trainable variables:")
            for var in self.trainable_variables:
                self.log.debug(f"{var.name}: {var.shape}")
            self.summary(
                print_fn=self.log.debug, show_trainable=True
            )  # Will show number of parameters

    def save_checkpoint(self, savepath: "Path") -> None:
        (savepath / self.ckpt_path).mkdir(parents=True, exist_ok=True)
        tf.train.Checkpoint(
            self,
        ).save(f"{savepath / self.ckpt_path}/")

        clear_session()

    def load_checkpoint(self, loadpath: "Path") -> None:
        self.build_model()

        tf.train.Checkpoint(
            self,
        ).restore(
            tf.train.latest_checkpoint(f"{loadpath / self.ckpt_path}/")
        ).expect_partial()

        clear_session()

    @override
    def get_config(self) -> dict[str, "Any"]:
        return {**super().get_config()}

    @override
    @classmethod
    def from_config(cls, config: dict[str, "Any"]):
        global NFLOWMODELSTEP
        return cls(NFLOWMODELSTEP)

    def build_from_config(self, _config: dict[str, "Any"]) -> None:
        self.build_model()

    @override
    def set_seed(self, seed: int = 0) -> None:
        seed = self.seed + seed
        self.rng.reset_from_seed(seed)


class TFNFlowInference:
    """A trained flow without its training data: what Sim and Posterior call.

    Built with placeholder weights, which a model file then overwrites.
    """

    u_to_z = TFNFlowModel.u_to_z
    z_to_u = TFNFlowModel.z_to_u
    z_to_u_steps = TFNFlowModel.z_to_u_steps

    def __init__(
        self,
        *,
        n_u_latents: int,
        physical_latents: bool,
        n_layers: int,
        n_hidden_units: int,
        activation: str | None,
        batch_normalisation: bool,
        sas_scale: float,
    ) -> None:
        self.trainable: bool = False
        self.n_u_latents = n_u_latents
        self.physical_latents = physical_latents
        self.n_physical_latents = 1 if physical_latents else 0
        self.n_flow_latents = self.n_u_latents + self.n_physical_latents

        bijectors, self.permute = build_flow_bijectors(
            self.n_flow_latents,
            n_layers,
            n_hidden_units,
            None if activation is None else getattr(tf.nn, activation),
            batch_normalisation=batch_normalisation,
            physical_latents=physical_latents,
            sas_scale=sas_scale,
            mean=tf.zeros(self.n_flow_latents),
            std=tf.ones(self.n_flow_latents),
        )
        self.flow = tfd.TransformedDistribution(
            distribution=tfd.MultivariateNormalDiag(
                loc=tf.zeros(self.n_flow_latents),
                scale_diag=tf.ones(self.n_flow_latents),
            ),
            bijector=bijectors,
        )
