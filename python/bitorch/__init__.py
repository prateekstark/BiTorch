"""
BiTorch — High-Performance Binary Neural Network Library for C++ and PyTorch.

Provides drop-in PyTorch-compatible modules (`bitorch.nn`), functional ops
(`bitorch.functional`), Binary Optimizer (`bitorch.optim.Bop`), and utilities
(`bitorch.convert_model`, `bitorch.model_memory_stats`) accelerated by custom
AVX2/POPCNT CPU and Warp-Ballot/Tiled-POPC CUDA kernels.
"""

from . import _C
from . import functional
from . import nn
from . import optim
from . import ff
from . import hf
from .checkpoint import save_packed, load_packed
from .utils import (
    BinaryTensor,
    convert_model,
    freeze_model,
    unfreeze_model,
    model_memory_stats,
)

__version__ = "1.0.0"


def backend_info() -> dict:
    """Return hardware and compiled backend capabilities (AVX2, POPCNT, OpenMP, CUDA)."""
    return _C.backend_info()


__all__ = [
    "__version__",
    "_C",
    "functional",
    "nn",
    "optim",
    "ff",
    "hf",
    "save_packed",
    "load_packed",
    "BinaryTensor",
    "backend_info",
    "convert_model",
    "freeze_model",
    "unfreeze_model",
    "model_memory_stats",
]
