"""Tests for W1A32 kernels, BayesBiNN2 optimizer & layers, STE layers, and Binary Transformers."""

import pytest
import torch
import torch.nn as nn

import bitorch
import bitorch.functional as BF
import bitorch.nn as bnn
import bitorch.optim as boptim

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def ref_sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [
    (1, 16, 7),
    (1, 64, 64),
    (3, 33, 65),
    (16, 128, 256),
    (32, 256, 513),
])
def test_w1a32_linear_packed_exactness(device, shape):
    torch.manual_seed(10)
    M, N, K = shape
    A = torch.randn(M, K, device=device)
    W = torch.randn(N, K, device=device)
    alpha = torch.rand(N, device=device) + 0.1
    bias = torch.randn(N, device=device)

    w_packed = BF.pack_bits(W)
    out = BF.w1a32_linear_packed(A, w_packed, K, alpha, bias)
    ref = (A @ ref_sign(W).t()) * alpha.unsqueeze(0) + bias.unsqueeze(0)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("binary_activations", [False, True])
def test_bayes_binary_linear_modes_lrt_and_freeze(device, binary_activations):
    torch.manual_seed(11)
    layer = bnn.BayesBinaryLinear(
        128, 64, bias=True, tau=4.0, binary_activations=binary_activations
    ).to(device)
    x = torch.randn(8, 16, 128, device=device, requires_grad=True)

    # Sample mode + backward
    y = layer(x)
    y.sum().backward()
    assert layer.lam.grad is not None and layer.lam.grad.abs().sum() > 0
    assert layer.alpha.grad is not None

    # LRT mode + backward
    layer.lrt = True
    layer.zero_grad()
    y_lrt = layer(x)
    y_lrt.sum().backward()
    assert layer.lam.grad is not None and layer.lam.grad.abs().sum() > 0
    layer.lrt = False

    # MAP mode: packed frozen inference MUST match exact FP32 reference!
    layer.eval()
    layer.mode = "map"
    with torch.no_grad():
        x_in = ref_sign(x.detach()) if binary_activations else x.detach()
        ref = torch.nn.functional.linear(x_in, ref_sign(layer.lam) * layer.alpha[:, None], layer.bias)
        layer.freeze()
        out_frozen = layer(x.detach())
    assert torch.allclose(out_frozen, ref, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_bayesbinn2_optimizer_and_posterior_stats(device):
    torch.manual_seed(12)
    model = bnn.BinaryTransformerEncoder(
        in_dim=32, d_model=64, nhead=4, num_layers=1, num_classes=4,
        layer_type="bayes", binary_activations=False,
    ).to(device)
    opt = boptim.BayesBiNN2.from_model(
        model, lr=1e-2, lr_binary=5e-2, prior=1e-3, lam_max=6.0, natural=True
    )
    x = torch.randn(8, 12, 32, device=device)
    y = torch.randint(0, 4, (8,), device=device)
    for _ in range(3):
        opt.zero_grad()
        loss = nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        opt.step()

    stats = opt.posterior_stats()
    assert "lam_abs" in stats and stats["lam_abs"] <= 6.01
    assert "entropy" in stats and stats["entropy"] >= 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ste", ["clipped", "approx_sign", "identity", "tanh"])
def test_ste_binary_linear_and_clip(device, ste):
    torch.manual_seed(13)
    layer = bnn.STEBinaryLinear(128, 64, bias=True, ste=ste, binary_activations=False).to(device)
    x = torch.randn(4, 128, device=device)
    y = layer(x)
    y.sum().backward()
    assert layer.weight.grad is not None

    with torch.no_grad():
        layer.weight.mul_(5.0)
    boptim.clip_ste_weights(layer, value=1.0)
    assert layer.weight.abs().max().item() <= 1.0 + 1e-6

    layer.eval().freeze()
    with torch.no_grad():
        y_frozen = layer(x)
        ref = torch.nn.functional.linear(x, ref_sign(layer.weight) * layer.alpha[:, None], layer.bias)
    assert torch.allclose(y_frozen, ref, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layer_type", ["bitorch", "bayes", "ste", "fp32"])
def test_binary_transformer_and_gpt(device, layer_type):
    torch.manual_seed(14)
    # Encoder
    enc = bnn.BinaryTransformerEncoder(
        in_dim=32, d_model=64, nhead=4, num_layers=2, num_classes=5,
        layer_type=layer_type, binary_activations=(layer_type == "bitorch"),
    ).to(device)
    x = torch.randn(4, 16, 32, device=device)
    out = enc(x)
    assert out.shape == (4, 5)
    out.sum().backward()

    bitorch.freeze_model(enc)
    with torch.no_grad():
        out_eval = enc(x)
    assert out_eval.shape == (4, 5)

    # Causal GPT
    gpt = bnn.BinaryGPT(
        vocab_size=64, d_model=64, nhead=4, num_layers=1,
        layer_type=layer_type, binary_activations=(layer_type == "bitorch"),
    ).to(device)
    idx = torch.randint(0, 64, (2, 12), device=device)
    logits = gpt(idx)
    assert logits.shape == (2, 12, 64)
    logits.sum().backward()
