"""Shared machinery for layers that execute on 1-bit packed weights.

`PackedWeightMixin`  - layers that keep a trainable FP32 latent and cache its packed bits.
`PackedBufferMixin`  - layers whose only weight storage is the packed `w_packed` buffer.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn

from .. import functional as BF


def symmetric_padding(padding, kernel_size, stride, dilation) -> Optional[Tuple[int, int]]:
    """Resolve int / tuple / 'valid' / 'same' to per-side (pad_h, pad_w).

    Returns None when 'same' would need different padding on opposite sides.
    """
    if not isinstance(padding, str):
        return BF._pair(padding)
    if padding == "valid":
        return (0, 0)
    if padding != "same":
        raise ValueError(f"Invalid padding '{padding}' (expected 'same', 'valid', int or tuple)")
    if BF._pair(stride) != (1, 1):
        raise ValueError("padding='same' is not supported for strided convolutions")
    totals = [d * (k - 1) for k, d in zip(BF._pair(kernel_size), BF._pair(dilation))]
    if any(t % 2 for t in totals):
        return None
    return (totals[0] // 2, totals[1] // 2)


def tensor_version(t: torch.Tensor) -> tuple:
    """Key that changes when `t` is modified in place or replaced (but not through `.data`)."""
    try:
        return (t.data_ptr(), t._version)
    except RuntimeError:  # inference tensors have no version counter
        return (t.data_ptr(), -1)


class PackedWeightMixin:
    """Caches the 1-bit packed form of a latent weight for `eval()` + `no_grad()` inference.

    The cache remembers which version of the latent it was built from, so optimizer
    steps, `load_state_dict()` and other in-place updates are picked up automatically.
    Writes through `param.data` bypass PyTorch's version counter: call `unfreeze()` after them.
    """

    _latent_name = "weight"

    def _init_packed_cache(self) -> None:
        self._frozen = False
        self._weight_packed: Optional[torch.Tensor] = None
        self._cached_alpha: Optional[torch.Tensor] = None
        self._packed_from: Optional[tuple] = None

    def _latent_version(self) -> tuple:
        # Runs on every inference call: skip nn.Module.__getattr__ unless the latent is
        # not a plain parameter (e.g. under torch.nn.utils.parametrize).
        p = self._parameters.get(self._latent_name)
        if p is None:
            p = getattr(self, self._latent_name)
        return tensor_version(p)

    @torch.no_grad()
    def freeze(self):
        """Pre-pack binary weights (and the XNOR-Net alpha, if derived from them) for inference."""
        w = getattr(self, self._latent_name).detach()
        if w.dim() == 4:
            w = w.permute(0, 2, 3, 1)  # [C_out, kH, kW, C_in] keeps channels word-aligned
        w = w.reshape(w.size(0), -1)
        if getattr(self, "weight_scale", False):
            self._weight_packed, self._cached_alpha = BF.pack_bits_with_alpha(w)
        else:
            self._weight_packed, self._cached_alpha = BF.pack_bits(w), None
        self._packed_from = self._latent_version()
        self._frozen = True
        return self

    def unfreeze(self):
        """Drop the packed cache (called automatically by `.train()` and device/dtype moves)."""
        self._init_packed_cache()
        return self

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def _use_packed(self) -> bool:
        return not self.training and not torch.is_grad_enabled()

    def _packed_weight(self) -> torch.Tensor:
        """Packed weights, rebuilt if the latent changed since they were packed."""
        if self._weight_packed is None or self._packed_from != self._latent_version():
            self.freeze()
        return self._weight_packed

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.unfreeze()
        return self

    def _apply(self, fn, *args, **kwargs):
        self.unfreeze()
        return super()._apply(fn, *args, **kwargs)

    def packed_weight_bytes(self) -> int:
        """Packed weight + alpha bytes (64-bit aligned estimate when not frozen)."""
        latent = getattr(self, self._latent_name)
        rows = latent.size(0)
        if self._weight_packed is not None:
            b = self._weight_packed.numel() * self._weight_packed.element_size()
        else:
            b = rows * ((latent.numel() // rows + 63) // 64) * 8
        if getattr(self, "weight_scale", True):
            b += rows * 4
        return b


class PackedBufferMixin:
    """Keeps integer packed bit buffers (`w_packed`, optional `w_packed2`) intact across `.to()` / dtype casts / state_dicts.

    CPU words are int64 and CUDA words int32, so moves between them re-pack the words.
    """

    _packed_buffer_names = ("w_packed", "w_packed2")

    def _apply(self, fn, *args, **kwargs):
        saved = {}
        for name in self._packed_buffer_names:
            if name in self._buffers:
                saved[name] = self._buffers[name]
                # Hide the bits so dtype casts (.half() / .float()) never touch them.
                self._buffers[name] = None
        try:
            super()._apply(fn, *args, **kwargs)
        finally:
            for name, old in saved.items():
                self._buffers[name] = old
        for name, old in saved.items():
            if old is not None:
                self._buffers[name] = BF.repack_bits(old, self.in_features, self.alpha.device)
        return self

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in self._packed_buffer_names:
            key = prefix + name
            src, dst = state_dict.get(key), self._buffers.get(name)
            if src is not None and dst is not None and src.dtype != dst.dtype:
                state_dict[key] = BF.repack_bits(src, self.in_features, dst.device)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def binary_source(linear: nn.Module) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(sign source, explicit alpha) of a linear layer; alpha is None when it is mean |W|."""
    latent = getattr(linear, getattr(linear, "_latent_name", "weight"))
    alpha = getattr(linear, "alpha", None)
    return latent.detach(), (alpha.detach().float() if alpha is not None else None)


def reads_child_weights_directly(parent: nn.Module) -> bool:
    """True if `parent` bypasses `child.forward()`, so swapping its Linear has no effect."""
    return isinstance(parent, nn.MultiheadAttention)


def replace_child(parent: nn.Module, name: str, new: nn.Module) -> None:
    """Swap a child layer, disabling parent fast paths that would ignore its forward()."""
    setattr(parent, name, new)
    if isinstance(parent, nn.TransformerEncoderLayer):
        # The eval fast path feeds linear1/linear2.weight straight to an FP32 kernel.
        parent.activation_relu_or_gelu = 0
