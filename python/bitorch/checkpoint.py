"""
True 1-Bit Packed `.bitorch` Checkpoint Format (up to 32x smaller on disk than FP32 .pt!).

Saves binary layers as compact 1-bit packed integer tensors + per-channel alpha
instead of full FP32 latent weights, and restores directly into frozen packed
inference buffers (or optionally unpacks back to {-1, +1} for further fine-tuning).
"""

import os
from typing import Any, Dict, Optional
import torch
import torch.nn as nn

from . import functional as BF
from .nn.linear import BinaryLinear
from .nn.conv import BinaryConv2d
from .nn.bayes import BayesBinaryLinear, BayesBinaryConv2d, BayesBinaryMixin
from .nn.ste_layers import STEBinaryLinear, STEBinaryConv2d

_PACKABLE = (
    BinaryLinear,
    BinaryConv2d,
    BayesBinaryLinear,
    BayesBinaryConv2d,
    STEBinaryLinear,
    STEBinaryConv2d,
)


@torch.no_grad()
def save_packed(model: nn.Module, path: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Save `model` in compact `.bitorch` 1-bit packed format.
    Binary layers are stored as 1-bit packed CPU uint64 (int64) tensors + alpha
    rather than FP32 latent weights (achieving up to 32x smaller files on disk!).
    """
    packed_layers: Dict[str, Dict[str, Any]] = {}
    skip_keys = set()

    for name, mod in model.named_modules():
        if isinstance(mod, _PACKABLE):
            prefix = f"{name}." if name else ""
            if isinstance(mod, BayesBinaryMixin):
                w = mod.lam.detach().cpu().float()
                alpha = mod.alpha.detach().cpu().float()
                skip_keys.add(prefix + "lam")
                skip_keys.add(prefix + "alpha")
            else:
                w = mod.weight.detach().cpu().float()
                skip_keys.add(prefix + "weight")
                if hasattr(mod, "alpha") and isinstance(mod.alpha, nn.Parameter):
                    alpha = mod.alpha.detach().cpu().float()
                    skip_keys.add(prefix + "alpha")
                else:
                    alpha = None

            orig_shape = list(w.shape)
            if isinstance(mod, (BinaryConv2d, BayesBinaryConv2d, STEBinaryConv2d)):
                w_flat = w.permute(0, 2, 3, 1).contiguous().view(w.size(0), -1)
            else:
                w_flat = w.contiguous().view(w.size(0), -1)

            if alpha is None and getattr(mod, "weight_scale", True):
                w_packed, alpha = BF.pack_bits_with_alpha(w_flat)
            else:
                w_packed = BF.pack_bits(w_flat)

            packed_layers[name] = {
                "w_packed": w_packed.cpu(),
                "alpha": alpha.cpu() if alpha is not None else None,
                "orig_shape": orig_shape,
                "is_conv": isinstance(mod, (BinaryConv2d, BayesBinaryConv2d, STEBinaryConv2d)),
            }

    # Save remaining (FP32) parameters & buffers (biases, norms, embeddings, heads)
    fp32_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if k not in skip_keys
    }

    payload = {
        "bitorch_format_version": 1,
        "packed_layers": packed_layers,
        "fp32_state": fp32_state,
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return {
        "path": path,
        "file_bytes": os.path.getsize(path),
        "num_packed_layers": len(packed_layers),
    }


@torch.no_grad()
def load_packed(
    model: nn.Module,
    path: str,
    device: Optional[torch.device] = None,
    unpack_weights: bool = False,
) -> Dict[str, Any]:
    """
    Load a `.bitorch` 1-bit packed checkpoint into `model`.
    By default (`unpack_weights=False`), populates each binary layer's frozen 1-bit
    packed buffer directly for immediate fast inference.
    If `unpack_weights=True`, also unpacks {-1, +1} into `weight`/`lam` for fine-tuning.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    target_dev = device or next(model.parameters(), torch.tensor(0)).device

    # Load non-binary state (norms, biases, embeddings, heads)
    model.load_state_dict(payload["fp32_state"], strict=False)

    mod_map = dict(model.named_modules())
    for name, info in payload["packed_layers"].items():
        if name not in mod_map:
            continue
        mod = mod_map[name]
        w_packed_cpu = info["w_packed"]
        alpha = info["alpha"]
        orig_shape = info["orig_shape"]
        is_conv = info["is_conv"]
        cols = 1
        for s in orig_shape[1:]:
            cols *= s

        # Repack to target device word width (int64 CPU / int32 CUDA)
        w_unpacked = BF.unpack_bits(w_packed_cpu, cols).to(target_dev)
        w_packed_dev = BF.pack_bits(w_unpacked)

        if alpha is not None:
            alpha_dev = alpha.to(target_dev)
            if hasattr(mod, "alpha") and isinstance(mod.alpha, nn.Parameter):
                mod.alpha.copy_(alpha_dev)
            else:
                mod._cached_alpha = alpha_dev
        else:
            if hasattr(mod, "_cached_alpha"):
                mod._cached_alpha = None

        mod._weight_packed = w_packed_dev
        mod._frozen = True
        if isinstance(mod, BayesBinaryMixin):
            mod.mode = "map"

        if unpack_weights:
            if is_conv:
                # w_unpacked is [Cout, kH*kW*Cin] -> [Cout, kH, kW, Cin] -> [Cout, Cin, kH, kW]
                c_out, c_in, kh, kw = orig_shape
                w_restored = w_unpacked.view(c_out, kh, kw, c_in).permute(0, 3, 1, 2).contiguous()
            else:
                w_restored = w_unpacked.view(orig_shape)
            if isinstance(mod, BayesBinaryMixin):
                mod.lam.copy_(w_restored * 2.0)
            else:
                mod.weight.copy_(w_restored)

    model.to(target_dev)
    if not unpack_weights:
        model.eval()
        # Re-ensure frozen buffers are on target_dev after model.to()
        for name, info in payload["packed_layers"].items():
            if name in mod_map:
                mod = mod_map[name]
                cols = 1
                for s in info["orig_shape"][1:]:
                    cols *= s
                w_unp = BF.unpack_bits(info["w_packed"], cols).to(target_dev)
                mod._weight_packed = BF.pack_bits(w_unp)
                if info["alpha"] is not None and not (hasattr(mod, "alpha") and isinstance(mod.alpha, nn.Parameter)):
                    mod._cached_alpha = info["alpha"].to(target_dev)
                mod._frozen = True

    return payload.get("metadata", {})
