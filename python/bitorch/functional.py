"""Functional interface for BiTorch (mirroring torch.nn.functional)."""

from typing import Optional, Tuple, Union
import torch
from . import _C


def _pair(v: Union[int, Tuple[int, int]]) -> Tuple[int, int]:
    if isinstance(v, int):
        return (v, v)
    return (int(v[0]), int(v[1]))


def pack_bits(x: torch.Tensor) -> torch.Tensor:
    """Pack FP32 tensor along its last dimension into 1-bit storage (int64 CPU / int32 CUDA)."""
    return _C.pack_bits(x)


def pack_bits_with_alpha(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-bit packing + per-row L1 mean alpha computation."""
    return _C.pack_bits_with_alpha(x)


def unpack_bits(packed: torch.Tensor, orig_cols: int) -> torch.Tensor:
    """Unpack 1-bit storage back to FP32 {-1, +1}."""
    return _C.unpack_bits(packed, orig_cols)


def repack_bits(packed: torch.Tensor, cols: int, device) -> torch.Tensor:
    """Move packed bits to `device`, converting between int64 (CPU) and int32 (CUDA) words."""
    device = torch.device(device)
    want = torch.int32 if device.type == "cuda" else torch.int64
    if packed.dtype != want:
        if want == torch.int32:
            packed = packed.contiguous().view(torch.int32)[:, : (cols + 31) // 32]
        else:
            if packed.size(1) % 2:
                packed = torch.nn.functional.pad(packed, (0, 1))
            packed = packed.contiguous().view(torch.int64)
    return packed.to(device).contiguous()


def bgemm(
    a_packed: torch.Tensor,
    b_packed: torch.Tensor,
    K: int,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """High-performance XNOR-POPCNT GEMM on CPU (AVX2/POPCNT) or CUDA (__popc)."""
    return _C.bgemm(a_packed, b_packed, K, alpha, bias)


def sign_ste(x: torch.Tensor, ste: str = "approx_sign") -> torch.Tensor:
    """
    Binarize tensor with Straight-Through Estimator (autograd-enabled).

    Args:
        x: Input FP32 tensor.
        ste: One of 'approx_sign' (Bi-Real Net), 'clipped' (HardTanh), 'identity', 'tanh'.
    """
    return _C.sign_ste(x, ste)


def binary_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    weight_scale: bool = True,
    ste: str = "approx_sign",
) -> torch.Tensor:
    """Autograd-enabled Binary Linear layer using XNOR-POPCNT GEMM + fused STE backward."""
    return _C.binary_linear(input, weight, bias, weight_scale, ste)


def binary_linear_packed(
    input: torch.Tensor,
    weight_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Inference-only W1A1 binary linear using pre-packed 1-bit weights."""
    return _C.binary_linear_packed(input, weight_packed, in_features, alpha, bias)


def w1a32_linear_packed(
    input: torch.Tensor,
    weight_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """W1A32 linear (1-bit packed weights x FP32 activations)."""
    return _C.w1a32_linear_packed(input, weight_packed, in_features, alpha, bias)


def w1a8_linear_packed(
    input: torch.Tensor,
    weight_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """W1A8 linear (1-bit packed weights x per-token INT8 activations)."""
    return _C.w1a8_linear_packed(input, weight_packed, in_features, alpha, bias)


@torch.no_grad()
def quantize_int8(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization of a [N, K] weight for `int8_linear`.

    Returns (weight_q, scale). The layout of weight_q is specific to the weight's device.
    """
    if weight.dim() != 2:
        raise ValueError(f"quantize_int8 expects a 2D weight, got {tuple(weight.shape)}")
    weight = weight.detach()
    if not weight.is_cuda:
        return _C.quantize_int8(weight)
    chunks, scales = [], []
    for rows in weight.split(256):  # small chunks are faster and bound the FP32 scratch
        w = rows.float()
        scale = w.abs().amax(dim=1).clamp_min_(1e-30).div_(127.0)
        q = (w / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
        q = torch.nn.functional.pad(q, (0, -q.size(1) % 4, 0, -q.size(0) % 32))
        # Interleave 32 rows so that a warp reads contiguous memory.
        q = q.view(torch.int32).view(-1, 32, q.size(1) // 4).transpose(1, 2)
        chunks.append(q.contiguous())
        scales.append(scale)
    return torch.cat(chunks), torch.cat(scales)


def int8_linear(
    input: torch.Tensor,
    weight_q: torch.Tensor,
    scale: torch.Tensor,
    in_features: int,
) -> torch.Tensor:
    """Inference-only linear with INT8 weights from `quantize_int8`."""
    return _C.int8_linear(input, weight_q, scale, in_features)


def packed_linear_vjp(
    grad_out: torch.Tensor,
    weight_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Input gradient of a packed linear layer: `(grad_out * alpha) @ sign(W)`."""
    return _C.packed_linear_vjp(grad_out, weight_packed, in_features, alpha)


def binary_conv2d(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[int, Tuple[int, int]] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
    weight_scale: bool = True,
    ste: str = "approx_sign",
) -> torch.Tensor:
    """Autograd-enabled Binary Conv2d using 1-bit im2col + XNOR-POPCNT GEMM."""
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    return _C.binary_conv2d(
        input, weight, bias, sh, sw, ph, pw, dh, dw, weight_scale, ste
    )


def binary_conv2d_packed(
    input: torch.Tensor,
    weight_packed: torch.Tensor,
    out_channels: int,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[int, Tuple[int, int]] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Ultra-fast inference-only Binary Conv2d using pre-packed 1-bit weights."""
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    dh, dw = _pair(dilation)
    return _C.binary_conv2d_packed(
        input, weight_packed, out_channels, kh, kw, sh, sw, ph, pw, dh, dw, alpha, bias
    )


def bop_flip_packed(
    w_packed: torch.Tensor,
    momentum: torch.Tensor,
    delta_w: torch.Tensor,
    in_features: int,
    gamma: float = 0.05,
    threshold: float = 1e-4,
) -> int:
    """In-place 1-bit Bop XOR weight flipper (CPU & CUDA). Returns flipped bit count."""
    return int(_C.bop_flip_packed(w_packed, momentum, delta_w, in_features, gamma, threshold))
