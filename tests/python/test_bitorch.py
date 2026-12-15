"""Comprehensive pytest suite for BiTorch (CPU & CUDA, kernels, autograd, modules, Bop, convergence)."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch
import bitorch.functional as BF
import bitorch.nn as bnn
import bitorch.optim as boptim


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def ref_sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cols", [1, 7, 31, 32, 33, 63, 64, 65, 128, 255, 512, 1024])
def test_pack_unpack_and_alpha(device, cols):
    torch.manual_seed(0)
    x = torch.randn(19, cols, device=device)
    packed, alpha = BF.pack_bits_with_alpha(x)
    unpacked = BF.unpack_bits(packed, cols)
    assert torch.equal(unpacked, ref_sign(x))
    assert torch.allclose(alpha, x.abs().mean(dim=1), atol=1e-5)

    bt = bitorch.BinaryTensor.pack(x, compute_alpha=True)
    assert torch.allclose(bt.unpack(apply_alpha=True), ref_sign(x) * alpha.unsqueeze(-1), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [
    (1, 1, 1),
    (1, 16, 64),
    (3, 7, 65),
    (16, 32, 128),
    (33, 67, 257),
    (64, 128, 512),
    (128, 256, 2048),
])
def test_bgemm_exactness(device, shape):
    torch.manual_seed(1)
    M, N, K = shape
    A = torch.randn(M, K, device=device)
    B = torch.randn(N, K, device=device)
    bias = torch.randn(N, device=device)

    a_p = BF.pack_bits(A)
    b_p, alpha = BF.pack_bits_with_alpha(B)

    out = BF.bgemm(a_p, b_p, K, alpha, bias)
    ref = (ref_sign(A) @ ref_sign(B).t()) * alpha.unsqueeze(0) + bias.unsqueeze(0)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cfg", [
    (2, 64, 64, 8, 8, 1, 1, 0),
    (2, 64, 64, 8, 8, 3, 1, 1),
    (2, 64, 128, 8, 8, 3, 2, 1),
    (2, 16, 32, 7, 7, 3, 1, 1),
    (1, 19, 23, 9, 9, 3, 1, 0),
])
def test_bconv2d_exactness(device, cfg):
    torch.manual_seed(2)
    B, Cin, Cout, H, W, k, s, p = cfg
    x = torch.randn(B, Cin, H, W, device=device)
    w = torch.randn(Cout, Cin, k, k, device=device)
    b = torch.randn(Cout, device=device)

    out = BF.binary_conv2d(x, w, b, stride=s, padding=p, weight_scale=True)
    alpha = w.abs().mean(dim=(1, 2, 3))
    ref = F.conv2d(ref_sign(x), ref_sign(w), None, stride=s, padding=p) * alpha.view(1, -1, 1, 1) + b.view(1, -1, 1, 1)
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ste", ["clipped", "approx_sign", "identity", "tanh"])
def test_sign_ste_gradients(device, ste):
    torch.manual_seed(3)
    x = torch.randn(64, 64, device=device, requires_grad=True)
    g = torch.randn_like(x)
    y = BF.sign_ste(x, ste=ste)
    assert torch.equal(y.detach(), ref_sign(x.detach()))
    y.backward(g)

    with torch.no_grad():
        if ste == "clipped":
            expected = torch.where(x.abs() <= 1.0, g, torch.zeros_like(g))
        elif ste == "approx_sign":
            expected = torch.where(x.abs() <= 1.0, g * (2.0 - 2.0 * x.abs()), torch.zeros_like(g))
        elif ste == "identity":
            expected = g
        else:
            expected = g * (1.0 - torch.tanh(x) ** 2)
    assert torch.allclose(x.grad, expected, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_binary_linear_module_autograd_and_freeze(device):
    torch.manual_seed(4)
    layer = bnn.BinaryLinear(256, 128, bias=True, ste="approx_sign").to(device)
    x = torch.randn(32, 256, device=device, requires_grad=True)
    y_train = layer(x)
    y_train.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    assert layer.bias.grad is not None and layer.bias.grad.abs().sum() > 0

    layer.eval()
    layer.freeze()
    assert layer.is_frozen
    with torch.no_grad():
        y_eval = layer(x.detach())
    assert torch.allclose(y_train.detach(), y_eval, atol=1e-3)

    layer.train()
    assert not layer.is_frozen


@pytest.mark.parametrize("device", DEVICES)
def test_binary_conv2d_module_autograd_and_freeze(device):
    torch.manual_seed(5)
    layer = bnn.BinaryConv2d(64, 64, kernel_size=3, padding=1, bias=True).to(device)
    x = torch.randn(4, 64, 8, 8, device=device, requires_grad=True)
    y_train = layer(x)
    y_train.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    assert layer.bias.grad is not None and layer.bias.grad.abs().sum() > 0

    layer.eval()
    layer.freeze()
    with torch.no_grad():
        y_eval = layer(x.detach())
    assert torch.allclose(y_train.detach(), y_eval, atol=1e-2)


def test_convert_model_and_memory_stats():
    model = nn.Sequential(
        nn.Linear(64, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    )
    bitorch.convert_model(model, keep_first_last=True)
    assert isinstance(model[0], nn.Linear)
    assert isinstance(model[2], bnn.BinaryLinear)
    assert isinstance(model[4], nn.Linear)

    bitorch.freeze_model(model)
    stats = bitorch.model_memory_stats(model)
    assert stats["binary_layers"] == 1
    assert stats["compression_ratio"] > 3.0


def test_training_convergence_and_bop():
    torch.manual_seed(42)
    # Separable synthetic classification task
    N, D, C = 256, 64, 4
    centers = torch.randn(C, D) * 2.0
    y = torch.randint(0, C, (N,))
    X = centers[y] + 0.5 * torch.randn(N, D)

    model = bnn.BinaryMLP(D, [128, 128], C)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    losses = []
    for _ in range(40):
        opt.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.25, f"Expected convergence, got {losses[0]:.3f} -> {losses[-1]:.3f}"

    # Also test Bop optimizer directly on a BinaryLinear
    bl = bnn.BinaryLinear(64, 32)
    bop = boptim.Bop([bl.weight], gamma=0.5, threshold=1e-6)
    bop.zero_grad()
    bl(torch.randn(16, 64)).pow(2).mean().backward()
    bop.step()
    assert bop.last_flip_count >= 0
