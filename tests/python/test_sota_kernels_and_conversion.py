"""Tests for W1.58A8 (BitNet b1.58 Ternary), W1x2A8 (Dual-Basis 1-bit), SVID,
activation-aware PTQ, static KV-cache, and .bitorch checkpoint round-trips.
"""

import os
import tempfile
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch.functional as BF
from bitorch.hf import BitLlamaConfig, BitLlamaForCausalLM, PackedBitLinear, quantize_model_1bit

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("M", [1, 2, 5, 16, 33])
@pytest.mark.parametrize("K", [31, 64, 127, 256])
def test_w158a8_ternary_exactness(device, M, K):
    torch.manual_seed(42)
    N = 73
    x = torch.randn(M, K, device=device)
    w = torch.randn(N, K, device=device)
    b = torch.randn(N, device=device)

    pos, neg, alpha = BF.pack_ternary_with_alpha(w)
    out = BF.w158a8_linear_packed(x, pos, neg, K, alpha, b)

    s_x = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    xq = (x / s_x).round().clamp(-127, 127) * s_x
    w_t = ((BF.unpack_bits(pos, K) > 0).float() - (BF.unpack_bits(neg, K) > 0).float()) * alpha.unsqueeze(1)
    ref = F.linear(xq, w_t, b)
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.9995, f"W1.58A8 mismatch on {device} M={M} K={K}: cos={cos}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("M", [1, 2, 5, 16, 33])
@pytest.mark.parametrize("K", [31, 64, 127, 256])
def test_w1x2a8_dual_basis_exactness(device, M, K):
    torch.manual_seed(123)
    N = 73
    x = torch.randn(M, K, device=device)
    w = torch.randn(N, K, device=device)
    b = torch.randn(N, device=device)

    w1, a1, w2, a2 = BF.pack_dual_basis(w)
    out = BF.w1x2a8_linear_packed(x, w1, w2, K, a1, a2, b)

    s_x = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    xq = (x / s_x).round().clamp(-127, 127) * s_x
    w_d = BF.unpack_bits(w1, K) * a1.unsqueeze(1) + BF.unpack_bits(w2, K) * a2.unsqueeze(1)
    ref = F.linear(xq, w_d, b)
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.9995, f"W1x2A8 mismatch on {device} M={M} K={K}: cos={cos}"


def test_svid_beats_naive_on_nonuniform_columns():
    torch.manual_seed(7)
    # Construct weight with strong column scale variation (typical of LLM outliers)
    col_scales = torch.exp(torch.randn(1, 256) * 0.8)
    w = torch.randn(128, 256) * col_scales

    wp_n, a_n = BF.pack_bits_with_alpha(w)
    w_naive = BF.unpack_bits(wp_n, 256) * a_n.unsqueeze(1)

    wp_s, g, h = BF.pack_svid_1bit(w)
    w_svid = (BF.unpack_bits(wp_s, 256) * g.unsqueeze(1)) * h.unsqueeze(0)

    mse_naive = (w - w_naive).pow(2).mean().item()
    mse_svid = (w - w_svid).pow(2).mean().item()
    assert mse_svid < mse_naive * 0.85, f"Expected SVID ({mse_svid:.4f}) << naive ({mse_naive:.4f})"


@pytest.mark.parametrize("mode,svid", [("w1a8", True), ("w158a8", False), ("w1x2a8", False)])
def test_packed_bit_linear_device_repack_and_quantize_model(mode, svid):
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(64, 96, bias=True), nn.ReLU(), nn.Linear(96, 32, bias=False))
    x = torch.randn(4, 64)
    q_mlp = quantize_model_1bit(mlp, mode=mode, svid=svid, skip=(), calib_inputs=[x])
    assert isinstance(q_mlp[0], PackedBitLinear)
    y_cpu = q_mlp(x)
    assert y_cpu.shape == (4, 32)
    assert torch.isfinite(y_cpu).all()

    if torch.cuda.is_available():
        q_mlp = q_mlp.cuda()
        y_cuda = q_mlp(x.cuda()).cpu()
        cos = F.cosine_similarity(y_cpu.flatten(), y_cuda.flatten(), dim=0).item()
        assert cos > 0.999, f"CPU/CUDA mismatch for mode={mode}, svid={svid}: cos={cos}"
        q_mlp = q_mlp.cpu()
        y_cpu2 = q_mlp(x)
        assert torch.allclose(y_cpu, y_cpu2, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,svid", [("w1a8", True), ("w158a8", False), ("w1x2a8", False)])
def test_bitllama_sota_modes_checkpoint_and_static_kv_cache(device, mode, svid):
    torch.manual_seed(99)
    cfg = BitLlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        quant_mode=mode,
        svid=svid,
    )
    model = BitLlamaForCausalLM(cfg, device=device).eval()
    prompt = torch.tensor([[1, 5, 12, 33]], dtype=torch.long, device=device)

    # Greedy generation with static KV cache must match step-by-step full forward!
    gen = model.generate(prompt, max_new_tokens=6, temperature=0.0, repetition_penalty=1.0, int8_head=False)
    assert gen.shape == (1, 10)
    with torch.no_grad():
        full_logits, _ = model.forward(gen[:, :-1], kv_caches=None, int8_head=False)
        ref_next = full_logits[:, 3:, :].argmax(dim=-1)
    assert torch.equal(gen[:, 4:], ref_next), f"Static KV cache diverged from full forward ({mode}, {device})"

    # Save & reload portable .bitorch checkpoint
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, f"test_{mode}.bitorch")
        model.save_bitorch(ckpt)
        reloaded = BitLlamaForCausalLM.from_bitorch(ckpt, device=device).eval()
        with torch.no_grad():
            l1, _ = model.forward(prompt, int8_head=False)
            l2, _ = reloaded.forward(prompt, int8_head=False)
        cos = F.cosine_similarity(l1.flatten(), l2.flatten(), dim=0).item()
        assert cos > 0.9995, f"Reloaded checkpoint mismatch ({mode}, {device}): cos={cos}"


def test_pack_dual_basis_degenerate_rows():
    """Constant, all-zero, and rank-1 rows must not explode 2x2 determinant."""
    w = torch.randn(8, 64)
    w[0] = 0.0
    w[1] = 2.5
    w[2] = -1.75
    w[3] = 1e-7
    w1, a1, w2, a2 = BF.pack_dual_basis(w)
    assert torch.isfinite(a1).all() and torch.isfinite(a2).all()
    rec = BF.unpack_bits(w1, 64) * a1.unsqueeze(1) + BF.unpack_bits(w2, 64) * a2.unsqueeze(1)
    assert torch.allclose(rec[0], torch.zeros(64), atol=1e-5)
    assert torch.allclose(rec[1], torch.full((64,), 2.5), atol=1e-4)
    assert torch.allclose(rec[2], torch.full((64,), -1.75), atol=1e-4)


@pytest.mark.parametrize("mode,svid", [("w158a8", False), ("w1x2a8", False), ("w1a8", True)])
def test_packed_linear_dequantize_to_bayes_and_lora(mode, svid):
    torch.manual_seed(11)
    lin = nn.Linear(64, 32, bias=True)
    p = PackedBitLinear.from_linear(lin, mode=mode, svid=svid)
    w_deq = p.dequantize()
    x = torch.randn(4, 64)
    cos_fwd = F.cosine_similarity(p(x).flatten(), F.linear(x, w_deq, p.bias).flatten(), dim=0).item()
    assert cos_fwd > 0.999

    bayes = p.to_bayes()
    assert bayes.lam.shape == (32, 64)
    assert torch.isfinite(bayes.alpha).all()

    lora = p.to_binary_lora(rank=4)
    y_lora = lora(x)
    assert y_lora.shape == (4, 32) and torch.isfinite(y_lora).all()


def test_bitllama_invalid_lora_mode_and_rope_cache_clear():
    cfg = BitLlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        quant_mode="w158a8", lora_rank=4,
    )
    with pytest.raises(ValueError, match="BinaryLoRALinear requires a 1-bit mode"):
        BitLlamaForCausalLM(cfg)

    cfg_ok = BitLlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        quant_mode="w158a8", lora_rank=0,
    )
    m = BitLlamaForCausalLM(cfg_ok)
    _ = m(torch.tensor([[1, 2, 3]]))
    assert m._rope_cache is not None
    m.to("cpu")
    assert m._rope_cache is None

