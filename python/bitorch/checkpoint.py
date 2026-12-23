"""1-bit packed `.bitorch` checkpoint serialization.

Saves binary layers as bit-packed integer tensors plus per-channel alpha scales
instead of FP32 latent weights. Loading restores both the frozen packed buffers and
latents that binarize (and scale) to exactly the saved weights.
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
    strict: bool = True,
    weights_only: bool = True,
) -> Dict[str, Any]:
    """
    Load a `.bitorch` 1-bit packed checkpoint into `model`.

    Each binary layer gets its packed bits directly (ready for fast inference) and a latent
    `weight`/`lam` that reproduces them, so `.to()`, `.train()` and re-saving keep the weights.

    Args:
        unpack_weights: Keep the model in its current train/eval mode for fine-tuning
            (default: switch to `eval()` for inference).
        strict: Raise if the checkpoint and `model` do not match exactly.
        weights_only: Refuse to unpickle arbitrary objects. Only disable this for trusted
            files whose metadata holds custom Python objects.
    """
    payload = torch.load(path, map_location="cpu", weights_only=weights_only)
    target_dev = device or next(model.parameters(), torch.tensor(0)).device
    layers = payload["packed_layers"]

    mod_map = {n: m for n, m in model.named_modules() if isinstance(m, _PACKABLE)}
    result = model.load_state_dict(payload["fp32_state"], strict=False)
    covered = {
        (f"{name}." if name else "") + leaf for name in layers for leaf in ("weight", "lam", "alpha")
    }
    missing = [k for k in result.missing_keys if k not in covered]
    unexpected = result.unexpected_keys + [n for n in layers if n not in mod_map]
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"{path} does not match the model: missing keys {missing}, unexpected keys {unexpected}"
        )
    model.to(target_dev)

    for name, info in layers.items():
        if name not in mod_map:
            continue
        mod = mod_map[name]
        latent = getattr(mod, mod._latent_name)
        if list(latent.shape) != list(info["orig_shape"]):
            raise RuntimeError(
                f"{path}: layer '{name}' has shape {info['orig_shape']}, model expects {list(latent.shape)}"
            )
        cols = latent[0].numel()
        alpha = info["alpha"].to(target_dev) if info["alpha"] is not None else None

        signs = BF.unpack_bits(info["w_packed"], cols).to(target_dev)
        if isinstance(mod, BayesBinaryMixin):
            signs = signs * 2.0
        if isinstance(getattr(mod, "alpha", None), nn.Parameter):
            mod.alpha.copy_(alpha)
        elif alpha is not None:
            # alpha is mean |W| here, so the latent has to carry it.
            signs = signs * alpha.view(-1, 1)
        if info["is_conv"]:
            c_out, c_in, kh, kw = latent.shape
            signs = signs.view(c_out, kh, kw, c_in).permute(0, 3, 1, 2)
        latent.copy_(signs.reshape(latent.shape))

        mod._weight_packed = BF.repack_bits(info["w_packed"], cols, target_dev)
        mod._cached_alpha = alpha if getattr(mod, "weight_scale", False) else None
        mod._packed_from = mod._latent_version()
        mod._frozen = True
        if isinstance(mod, BayesBinaryMixin):
            mod.mode = "map"

    if not unpack_weights:
        model.eval()

    return payload.get("metadata", {})
