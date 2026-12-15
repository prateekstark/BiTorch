"""Comprehensive unit tests for BiTorch RetNet 2.0 (parallel == recurrent == chunkwise, delta memory, short_conv, LM, generate)."""

import pytest
import torch

import bitorch
import bitorch.nn as bnn
import bitorch.optim as boptim

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("memory,beta_max,short_conv", [
    ("none", 1.0, 0),
    ("delta", 1.0, 0),
    ("delta", 2.0, 0),
    ("delta", 2.0, 4),
    ("none", 1.0, 3),
])
@pytest.mark.parametrize("layer_type,bin_act", [
    ("bitorch", True),
    ("bayes", False),
    ("ste", False),
])
def test_retnet_three_modes_equivalence(device, memory, beta_max, short_conv, layer_type, bin_act):
    """Verify parallel, chunkwise, and token-by-token recurrent modes match bit-for-bit!"""
    torch.manual_seed(42)
    msr = bnn.BinaryMultiScaleRetention(
        d_model=64,
        n_heads=4,
        value_factor=2,
        memory=memory,
        beta_max=beta_max,
        short_conv=short_conv,
        layer_type=layer_type,
        binary_activations=bin_act,
    ).to(device)
    bitorch.freeze_model(msr)

    B, T = 2, 16
    x = torch.randn(B, T, 64, device=device)

    with torch.no_grad():
        y_par, s_par = msr(x, mode="parallel", return_state=True)
        y_chk, s_chk = msr(x, mode="chunkwise", chunk_size=5)

        # Token-by-token streaming recurrent mode with absolute offset!
        outs = []
        s_rec = None
        for t in range(T):
            yt, s_rec = msr(x[:, t:t + 1], state=s_rec, offset=t, mode="recurrent")
            outs.append(yt)
        y_rec = torch.cat(outs, dim=1)

    assert torch.allclose(y_par, y_chk, atol=1e-3, rtol=1e-3), f"max err={(y_par - y_chk).abs().max()}"
    assert torch.allclose(y_par, y_rec, atol=1e-3, rtol=1e-3), f"max err={(y_par - y_rec).abs().max()}"

    # Final recurrent states must also match!
    S_par = s_par[0] if isinstance(s_par, tuple) else s_par
    S_chk = s_chk[0] if isinstance(s_chk, tuple) else s_chk
    S_rec = s_rec[0] if isinstance(s_rec, tuple) else s_rec
    assert torch.allclose(S_par, S_chk, atol=1e-3, rtol=1e-3)
    assert torch.allclose(S_par, S_rec, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layer_type,bin_act", [
    ("bitorch", True),
    ("bayes", False),
    ("ste", False),
])
def test_retnet_lm_train_freeze_and_generate(device, layer_type, bin_act):
    torch.manual_seed(7)
    cfg = bnn.BinaryRetNetConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        memory="delta",
        beta_max=2.0,
        short_conv=4,
        layer_type=layer_type,
        binary_activations=bin_act,
    )
    model = bnn.BinaryRetNetLM(cfg).to(device)
    ids = torch.randint(0, 64, (2, 16), device=device)
    targets = torch.randint(0, 64, (2, 16), device=device)

    # Training step
    if layer_type == "bayes":
        opt = boptim.BayesBiNN2.from_model(model, lr=1e-2, lr_binary=5e-2, natural=True)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    opt.zero_grad()
    logits, loss, _ = model(ids, targets=targets, mode="parallel")
    assert logits.shape == (2, 16, 64)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    opt.step()

    # Freeze + O(1) recurrent generate()
    bitorch.freeze_model(model)
    prompt = torch.randint(0, 64, (2, 8), device=device)
    gen = model.generate(prompt, max_new_tokens=6, temperature=0.0, prefill_chunk=4)
    assert gen.shape == (2, 14)

    stats = bitorch.model_memory_stats(model)
    assert stats["binary_layers"] == 2 * 7  # 2 layers x (q, k, v, g, o, up, down)
    assert stats["compression_ratio"] > 1.5
