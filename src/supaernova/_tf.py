import os

NPROC = str(os.cpu_count())

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_GPU_THREAD_MODE"] = "gpu_private"
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ["TF_GPU_ALLOCATOR"] = "BFC"

# Number of CPUs available
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

# Number of CPU cores available
os.environ["TF_NUM_INTRAOP_THREADS"] = NPROC
os.environ["OMP_NUM_THREADS"] = NPROC
os.environ["MKL_NUM_THREADS"] = NPROC

NPROC = int(NPROC)

import gc
from contextlib import nullcontext

import tensorflow as tf
import tensorflow_probability as tfp  # noqa: F401
from tensorflow import keras as ks
from tensorflow_probability import bijectors as tfb  # noqa: F401
from tensorflow_probability import distributions as tfd  # noqa: F401


class EarlyStopping(ks.callbacks.EarlyStopping):
    """`EarlyStopping` for `fit(validation_freq=k)`.

    Keras only advances the patience counter on epochs that have a `val_loss`, so with `validation_freq=k` a
    `patience` of N would mean N validations (k x N epochs), and it logs a warning on every unvalidated epoch.
    Here `patience` stays in epochs (rounded up to a whole number of validations) and those epochs are skipped silently.
    """

    def __init__(
        self, *args, patience: int = 0, validation_freq: int = 1, **kwargs
    ) -> None:
        super().__init__(
            *args, patience=-(-patience // max(validation_freq, 1)), **kwargs
        )

    def get_monitor_value(self, logs):
        return (logs or {}).get(self.monitor)


ks.utils.set_random_seed(1)
tf.config.experimental.enable_op_determinism()
tf.config.experimental.enable_tensor_float_32_execution(False)

GPUS = tf.config.list_physical_devices("GPU")
tf.config.set_soft_device_placement(True)
for gpu in GPUS:
    tf.config.experimental.set_memory_growth(gpu, True)
tf.config.threading.set_inter_op_parallelism_threads(NPROC)
tf.config.threading.set_intra_op_parallelism_threads(NPROC)

tf.config.optimizer.set_experimental_options(
    {
        "layout_optimizer": False,
        "constant_folding": True,
        "shape_optimization": True,
        "remapping": True,
        "arithmetic_optimization": True,
        "dependency_optimization": True,
        "loop_optimization": True,
        "function_optimization": True,
        "debug_stripper": True,
        "disable_model_pruning": False,
        "scoped_allocator_optimization": True,
        "pin_to_host_optimization": False,
        "implementation_selector": True,
        "auto_mixed_precision": False,
        "disable_meta_optimizer": False,
        "min_graph_nodes": 0,
        "auto_parallel": False,
    }
)

IS_GPU = len(GPUS) > 0
IS_ROCM = any(
    "AMD" in tf.config.experimental.get_device_details(gpu).get("device_name", "")
    for gpu in GPUS
)
TF_CTX = tf.device("/CPU:0") if IS_ROCM else nullcontext()
# Global XLA switch, AND-ed with each stage's own `jit_compile` option: False here disables XLA everywhere
JIT_COMPILE = True

HUGE = tf.float16.max


def mem_trace() -> dict[str, str]:
    trace: dict[str, str] = {}
    if IS_GPU:
        trace = {
            k: f"{(v * 1e-9):.2f}GB"
            for k, v in tf.config.experimental.get_memory_info("GPU:0").items()
        }
    return trace


def clear_session() -> None:
    ks.backend.clear_session()
    gc.collect()
