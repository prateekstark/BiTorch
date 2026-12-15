"""High-level BiTorch utilities: BinaryTensor, model conversion, freezing, and memory analytics."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn

from . import functional as BF
from .nn.linear import BinaryLinear
from .nn.conv import BinaryConv2d
from .nn.bayes import BayesBinaryLinear, BayesBinaryConv2d, BayesBinaryMixin
from .nn.ste_layers import STEBinaryLinear, STEBinaryConv2d

_ALL_BINARY_MODULES = (
    BinaryLinear,
    BinaryConv2d,
    BayesBinaryLinear,
    BayesBinaryConv2d,
    STEBinaryLinear,
    STEBinaryConv2d,
)


class BinaryTensor:
    """
    Compact 1-bit packed tensor representation providing up to 32x memory
    compression over FP32 tensors on both CPU (int64 words) and CUDA (int32 words).
    """

    def __init__(
        self,
        packed_data: torch.Tensor,
        original_shape: Tuple[int, ...],
        alpha: Optional[torch.Tensor] = None,
    ):
        self.packed_data = packed_data
        self.original_shape = tuple(original_shape)
        self.alpha = alpha

    @classmethod
    def pack(cls, tensor: torch.Tensor, compute_alpha: bool = False) -> "BinaryTensor":
        if compute_alpha:
            packed, alpha = BF.pack_bits_with_alpha(tensor)
            return cls(packed, tuple(tensor.shape), alpha)
        packed = BF.pack_bits(tensor)
        return cls(packed, tuple(tensor.shape), None)

    def unpack(self, apply_alpha: bool = False) -> torch.Tensor:
        cols = self.original_shape[-1]
        fp = BF.unpack_bits(self.packed_data, cols)
        if apply_alpha and self.alpha is not None:
            fp = fp * self.alpha.unsqueeze(-1)
        return fp.view(self.original_shape)

    @property
    def numel(self) -> int:
        n = 1
        for s in self.original_shape:
            n *= s
        return n

    @property
    def memory_bytes(self) -> int:
        b = self.packed_data.numel() * self.packed_data.element_size()
        if self.alpha is not None:
            b += self.alpha.numel() * self.alpha.element_size()
        return b

    @property
    def fp32_memory_bytes(self) -> int:
        return self.numel * 4

    @property
    def compression_ratio(self) -> float:
        mem = self.memory_bytes
        return (self.fp32_memory_bytes / mem) if mem > 0 else 0.0

    def __repr__(self) -> str:
        return (
            f"BinaryTensor(shape={self.original_shape}, device={self.packed_data.device}, "
            f"bytes={self.memory_bytes}, compression={self.compression_ratio:.2f}x)"
        )


def freeze_model(model: nn.Module) -> nn.Module:
    """Pre-pack all binary layers in a model (setting BayesBinary* to MAP mode) for fast inference."""
    model.eval()
    for m in model.modules():
        if isinstance(m, BayesBinaryMixin):
            m.mode = "map"
        if isinstance(m, _ALL_BINARY_MODULES):
            m.freeze()
    return model


def unfreeze_model(model: nn.Module) -> nn.Module:
    """Unfreeze all binary layers for training."""
    for m in model.modules():
        if isinstance(m, _ALL_BINARY_MODULES):
            m.unfreeze()
    return model


def convert_model(
    model: nn.Module,
    keep_first_last: bool = True,
    weight_scale: bool = True,
    ste: str = "approx_sign",
    inplace: bool = True,
) -> nn.Module:
    """
    One-line converter that replaces `torch.nn.Linear` and `torch.nn.Conv2d`
    (groups=1) layers with `bitorch.nn.BinaryLinear` and `bitorch.nn.BinaryConv2d`.

    By default (`keep_first_last=True`), keeps the very first and very last
    Linear/Conv2d layers in FP32 following standard BNN accuracy best practices.
    """
    if not inplace:
        import copy
        model = copy.deepcopy(model)

    candidates = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) or (isinstance(mod, nn.Conv2d) and mod.groups == 1):
            candidates.append((name, mod))

    if keep_first_last and len(candidates) >= 2:
        skip = {candidates[0][0], candidates[-1][0]}
    else:
        skip = set()

    for name, mod in candidates:
        if name in skip:
            continue
        if isinstance(mod, nn.Linear):
            new_mod = BinaryLinear.from_linear(mod, weight_scale=weight_scale, ste=ste)
        else:
            new_mod = BinaryConv2d.from_conv2d(mod, weight_scale=weight_scale, ste=ste)

        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new_mod)

    return model


def model_memory_stats(model: nn.Module) -> Dict[str, float]:
    """
    Compute FP32 weight footprint vs BiTorch packed binary weight footprint.
    """
    fp32_bytes = 0
    packed_bytes = 0
    binary_layers = 0
    fp32_layers = 0

    for m in model.modules():
        if isinstance(m, _ALL_BINARY_MODULES):
            binary_layers += 1
            w = m.lam if isinstance(m, BayesBinaryMixin) else m.weight
            fp32_bytes += w.numel() * 4
            packed_bytes += m.packed_weight_bytes()
            if m.bias is not None:
                fp32_bytes += m.bias.numel() * 4
                packed_bytes += m.bias.numel() * 4
        elif type(m) in (nn.Linear, nn.Conv2d):
            fp32_layers += 1
            b = m.weight.numel() * 4
            if m.bias is not None:
                b += m.bias.numel() * 4
            fp32_bytes += b
            packed_bytes += b

    return {
        "fp32_mb": fp32_bytes / (1024.0 * 1024.0),
        "packed_mb": packed_bytes / (1024.0 * 1024.0),
        "compression_ratio": (fp32_bytes / packed_bytes) if packed_bytes > 0 else 1.0,
        "binary_layers": binary_layers,
        "fp32_layers": fp32_layers,
    }
