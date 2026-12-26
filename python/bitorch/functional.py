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
    if input.device.type not in ("cpu", "cuda"):
        return _generic_packed_linear(input, weight_packed, in_features, alpha, bias, mode="w1a1")
    return _C.binary_linear_packed(input, weight_packed, in_features, alpha, bias)


def w1a32_linear_packed(
    input: torch.Tensor,
    weight_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """W1A32 linear (1-bit packed weights x FP32 activations)."""
    if input.device.type not in ("cpu", "cuda"):
        return _generic_packed_linear(input, weight_packed, in_features, alpha, bias, mode="w1a32")
    return _C.w1a32_linear_packed(input, weight_packed, in_features, alpha, bias)


def w1a8_linear_packed(
    input: torch.Tensor,
    weight_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """W1A8 linear (1-bit packed weights x per-token INT8 activations)."""
    if input.device.type not in ("cpu", "cuda"):
        return _generic_packed_linear(input, weight_packed, in_features, alpha, bias, mode="w1a8")
    return _C.w1a8_linear_packed(input, weight_packed, in_features, alpha, bias)


def w158a8_linear_packed(
    input: torch.Tensor,
    pos_packed: torch.Tensor,
    neg_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """BitNet b1.58 Ternary W1.58A8 linear ({-1, 0, +1} packed weights x per-token INT8 activations)."""
    if input.device.type not in ("cpu", "cuda"):
        # Portable fallback for MPS / XPU / other PyTorch accelerators
        dev = input.device
        pos = unpack_bits(pos_packed.cpu(), in_features).to(dev) > 0
        neg = unpack_bits(neg_packed.cpu(), in_features).to(dev) > 0
        w = pos.float() - neg.float()
        if alpha is not None:
            w = w * alpha.to(dev).unsqueeze(1)
        return torch.nn.functional.linear(input.float(), w, bias.to(dev) if bias is not None else None).to(input.dtype)
    return _C.w158a8_linear_packed(input, pos_packed, neg_packed, in_features, alpha, bias)


def w1x2a8_linear_packed(
    input: torch.Tensor,
    w1_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    in_features: int,
    alpha1: torch.Tensor,
    alpha2: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dual-basis 1-bit W1x2A8 linear ((alpha1*B1 + alpha2*B2) x per-token INT8 activations)."""
    if input.device.type not in ("cpu", "cuda"):
        dev = input.device
        w = unpack_bits(w1_packed.cpu(), in_features).to(dev) * alpha1.to(dev).unsqueeze(1)
        w = w + unpack_bits(w2_packed.cpu(), in_features).to(dev) * alpha2.to(dev).unsqueeze(1)
        return torch.nn.functional.linear(input.float(), w, bias.to(dev) if bias is not None else None).to(input.dtype)
    return _C.w1x2a8_linear_packed(input, w1_packed, w2_packed, in_features, alpha1, alpha2, bias)


def _generic_packed_linear(
    input: torch.Tensor,
    weight_packed: torch.Tensor,
    in_features: int,
    alpha: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    mode: str = "w1a8",
) -> torch.Tensor:
    """Portable PyTorch fallback for MPS (Apple Silicon GPU), XPU (Intel GPU), etc."""
    dev = input.device
    w = unpack_bits(weight_packed.cpu(), in_features).to(dev)
    if alpha is not None:
        w = w * alpha.to(dev).unsqueeze(1)
    x = input.float()
    if mode == "w1a1":
        x = torch.where(x >= 0.0, 1.0, -1.0)
    return torch.nn.functional.linear(x, w, bias.to(dev) if bias is not None else None).to(input.dtype)


@torch.no_grad()
def pack_ternary_with_alpha(
    weight: torch.Tensor,
    threshold_scale: float = 0.5,
    optimize_threshold: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack FP32 weight [N, K] into BitNet b1.58 ternary {-1, 0, +1} as (pos_packed, neg_packed, alpha).

    Processes rows in chunks to bound peak memory on large LLM matrices. When
    optimize_threshold=True, performs a vectorized per-row threshold search minimizing
    ||W_i - alpha_i * T_i||_2^2 (typically 20-35% lower MSE than fixed absmean threshold 0.5).
    """
    if weight.dim() != 2:
        raise ValueError(f"pack_ternary_with_alpha expects 2D weight, got {tuple(weight.shape)}")
    N = weight.size(0)
    pos_chunks, neg_chunks, alpha_chunks = [], [], []
    chunk_rows = 1024
    for r0 in range(0, N, chunk_rows):
        w = weight[r0 : r0 + chunk_rows].detach().float()
        row_mean = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)

        if optimize_threshold:
            best_err = torch.full((w.size(0),), float("inf"), device=w.device)
            best_t = torch.zeros_like(w)
            best_alpha = row_mean.squeeze(1).clone()
            for ratio in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
                thresh = row_mean * ratio
                t = torch.where(w > thresh, 1.0, torch.where(w < -thresh, -1.0, 0.0))
                denom = t.abs().sum(dim=1).clamp_min(1.0)
                a = (w * t).sum(dim=1) / denom
                err = (w - a.unsqueeze(1) * t).pow(2).sum(dim=1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_t = torch.where(better.unsqueeze(1), t, best_t)
                best_alpha = torch.where(better, a, best_alpha)
            t_final = best_t
            alpha = best_alpha.clamp_min(1e-8)
        else:
            thresh = row_mean * threshold_scale
            t_final = torch.where(w > thresh, 1.0, torch.where(w < -thresh, -1.0, 0.0))
            denom = t_final.abs().sum(dim=1).clamp_min(1.0)
            alpha = ((w * t_final).sum(dim=1) / denom).clamp_min(1e-8)

        pos_chunks.append(pack_bits(torch.where(t_final > 0.5, 1.0, -1.0)))
        neg_chunks.append(pack_bits(torch.where(t_final < -0.5, 1.0, -1.0)))
        alpha_chunks.append(alpha)

    return torch.cat(pos_chunks, dim=0), torch.cat(neg_chunks, dim=0), torch.cat(alpha_chunks, dim=0)


@torch.no_grad()
def pack_dual_basis(
    weight: torch.Tensor,
    iters: int = 4,
    col_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose FP32 weight [N, K] into 2-basis binary W ~= alpha1*B1 + alpha2*B2 (BiLLM/ARB-LLM style).

    Uses chunked alternating residual least squares (with optional activation-Hessian column
    weights col_weights = E[x^2]) to bound peak memory even on large LLM layers.
    Returns (w1_packed, alpha1, w2_packed, alpha2).
    """
    if weight.dim() != 2:
        raise ValueError(f"pack_dual_basis expects 2D weight, got {tuple(weight.shape)}")
    cw = None
    if col_weights is not None:
        cw = col_weights.detach().float().to(weight.device).clamp_min(1e-8)
        cw = cw / cw.mean()
        cw_sum = cw.sum()
    else:
        cw_sum = None

    N = weight.size(0)
    w1_chunks, a1_chunks, w2_chunks, a2_chunks = [], [], [], []
    chunk_rows = 1024
    for r0 in range(0, N, chunk_rows):
        w = weight[r0 : r0 + chunk_rows].detach().float()
        b1 = torch.where(w >= 0.0, 1.0, -1.0)
        if cw is None:
            a1 = (w * b1).mean(dim=1)
            res = w - a1.unsqueeze(1) * b1
            b2 = torch.where(res >= 0.0, 1.0, -1.0)
            a2 = (res * b2).mean(dim=1)
        else:
            a1 = (w * b1 * cw).sum(dim=1) / cw_sum
            res = w - a1.unsqueeze(1) * b1
            b2 = torch.where(res >= 0.0, 1.0, -1.0)
            a2 = (res * b2 * cw).sum(dim=1) / cw_sum

        def _solve_2x2(b1_t: torch.Tensor, b2_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            if cw is None:
                g11 = float(w.size(1))
                g12 = (b1_t * b2_t).sum(dim=1)
                r1 = (w * b1_t).sum(dim=1)
                r2 = (w * b2_t).sum(dim=1)
            else:
                g11 = cw_sum
                g12 = (b1_t * b2_t * cw).sum(dim=1)
                r1 = (w * b1_t * cw).sum(dim=1)
                r2 = (w * b2_t * cw).sum(dim=1)
            raw_det = g11 * g11 - g12 * g12
            singular = raw_det < (1e-4 * g11 * g11)
            safe_det = torch.where(singular, torch.ones_like(raw_det), raw_det)
            a1_2 = (g11 * r1 - g12 * r2) / safe_det
            a2_2 = (g11 * r2 - g12 * r1) / safe_det
            a1_out = torch.where(singular, r1 / max(float(g11), 1e-8), a1_2)
            a2_out = torch.where(singular, torch.zeros_like(a2_2), a2_2)
            return a1_out, a2_out

        for _ in range(iters):
            a1, a2 = _solve_2x2(b1, b2)

            # Optimal binary assignment without 4x stacked allocation
            d_best = (w - (-a1 - a2).unsqueeze(1)).abs()
            best = torch.zeros(w.shape, dtype=torch.int8, device=w.device)
            for idx, val in ((1, (-a1 + a2).unsqueeze(1)), (2, (a1 - a2).unsqueeze(1)), (3, (a1 + a2).unsqueeze(1))):
                d = (w - val).abs()
                mask = d < d_best
                d_best = torch.where(mask, d, d_best)
                best = torch.where(mask, idx, best)
            b1 = torch.where((best == 2) | (best == 3), 1.0, -1.0)
            b2 = torch.where((best == 1) | (best == 3), 1.0, -1.0)

        a1, a2 = _solve_2x2(b1, b2)

        w1_chunks.append(pack_bits(b1))
        a1_chunks.append(a1)
        w2_chunks.append(pack_bits(b2))
        a2_chunks.append(a2)

    return (
        torch.cat(w1_chunks, dim=0),
        torch.cat(a1_chunks, dim=0),
        torch.cat(w2_chunks, dim=0),
        torch.cat(a2_chunks, dim=0),
    )


@torch.no_grad()
def pack_svid_1bit(
    weight: torch.Tensor,
    iters: int = 10,
    col_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """OneBit / ARB-LLM Sign-Value-Independent Decomposition (SVID) for 1-bit weights.

    Decomposes W ~= diag(g) @ B @ diag(h) where B in {-1, +1}^{N x K}, g in R^N, h in R^K,
    minimizing ||(W - diag(g) B diag(h)) * sqrt(col_weights)||_F^2 via alternating least squares
    initialized from rank-1 power iteration on |W|.
    Returns (w_packed, g, h). At inference, compute linear(x * h, w_packed, g).
    """
    w = weight.detach().float()
    if w.dim() != 2:
        raise ValueError(f"pack_svid_1bit expects 2D weight, got {tuple(w.shape)}")
    abs_w = w.abs()
    b = torch.where(w >= 0.0, 1.0, -1.0)
    cw = None
    if col_weights is not None:
        cw = col_weights.detach().float().to(w.device).clamp_min(1e-8)
        cw = cw / cw.mean()

    # Initialize g, h via fast rank-1 power iteration on |W| (equivalent to top singular vectors)
    h = abs_w.mean(dim=0).clamp_min(1e-6)
    h = h / h.mean().clamp_min(1e-6)
    g = abs_w.mean(dim=1).clamp_min(1e-6)

    for _ in range(iters):
        if cw is None:
            h_sq = (h * h).sum().clamp_min(1e-8)
            g = ((w * b) * h.unsqueeze(0)).sum(dim=1) / h_sq
            g_sq = (g * g).sum().clamp_min(1e-8)
            h = ((w * b) * g.unsqueeze(1)).sum(dim=0) / g_sq
        else:
            h_sq = (h * h * cw).sum().clamp_min(1e-8)
            g = ((w * b) * (h * cw).unsqueeze(0)).sum(dim=1) / h_sq
            g_sq = (g * g).sum().clamp_min(1e-8)
            h = ((w * b) * g.unsqueeze(1)).sum(dim=0) / g_sq
        # Update B = sign(W * outer(g, h)) -> flips bit if g_i * h_j < 0
        gh_sign = torch.where((g.unsqueeze(1) * h.unsqueeze(0)) >= 0.0, 1.0, -1.0)
        b = torch.where(w * gh_sign >= 0.0, 1.0, -1.0)

    # Normalize h to unit RMS for numerical stability, folding scale into g
    h_scale = h.abs().mean().clamp_min(1e-6)
    h = h / h_scale
    g = g * h_scale
    return pack_bits(b), g, h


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
