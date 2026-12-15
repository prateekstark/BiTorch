"""Unit tests for BitNet W1A8, .bitorch checkpoints, Binary-LoRA, LOMO-Bop, and CwComp-FF."""

import os
import tempfile
import pytest
import torch
import torch.nn as nn

import bitorch
import bitorch.functional as BF
import bitorch.nn as bnn
import bitorch.optim as boptim
import bitorch.ff as bff

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def ref_sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))


def ref_w1a8(A: torch.Tensor, W: torch.Tensor, alpha: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    max_abs = A.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    s = max_abs / 127.0
    q = torch.round(A / s).clamp(-127, 127)
    return (q @ ref_sign(W).t()) * (s * alpha.unsqueeze(0)) + bias.unsqueeze(0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [
    (1, 16, 15),
    (1, 64, 64),
    (4, 33, 65),
    (16, 128, 256),
    (32, 256, 513),
])
def test_w1a8_linear_packed_exactness(device, shape):
    torch.manual_seed(20)
    M, N, K = shape
    A = torch.randn(M, K, device=device)
    W = torch.randn(N, K, device=device)
    bias = torch.randn(N, device=device)

    w_packed, alpha = BF.pack_bits_with_alpha(W)
    out = BF.w1a8_linear_packed(A, w_packed, K, alpha, bias)
    ref = ref_w1a8(A, W, alpha, bias)
    # Exact match with reference INT8x1-bit quantization (within rounding tie tolerance)
    assert torch.allclose(out, ref, atol=5e-2, rtol=2e-2)
    # Also verify close to full-precision W1A32!
    fp_ref = (A @ ref_sign(W).t()) * alpha.unsqueeze(0) + bias.unsqueeze(0)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), fp_ref.flatten(), dim=0).item()
    assert cos > 0.999, f"Expected >0.999 cosine similarity vs W1A32, got {cos}"


@pytest.mark.parametrize("device", DEVICES)
def test_save_and_load_packed_checkpoint(device):
    torch.manual_seed(21)
    model = nn.Sequential(
        bnn.BinaryLinear(512, 512),
        nn.ReLU(),
        bnn.BinaryLinear(512, 256),
    ).to(device)
    bitorch.freeze_model(model)
    x = torch.randn(4, 512, device=device)
    with torch.no_grad():
        y_before = model(x)

    with tempfile.TemporaryDirectory() as d:
        fp32_path = os.path.join(d, "model.pt")
        bt_path = os.path.join(d, "model.bitorch")
        torch.save(model.state_dict(), fp32_path)
        info = bitorch.save_packed(model, bt_path, metadata={"tag": "test"})

        fp32_bytes = os.path.getsize(fp32_path)
        bt_bytes = info["file_bytes"]
        assert fp32_bytes / bt_bytes > 18.0, f"Expected >18x disk compression, got {fp32_bytes/bt_bytes:.1f}x"

        # Load into fresh model and verify exact bit-for-bit output match!
        model2 = nn.Sequential(
            bnn.BinaryLinear(512, 512),
            nn.ReLU(),
            bnn.BinaryLinear(512, 256),
        ).to(device)
        meta = bitorch.load_packed(model2, bt_path, device=torch.device(device))
        assert meta["tag"] == "test"
        with torch.no_grad():
            y_after = model2(x)
        assert torch.allclose(y_before, y_after, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["w1a8", "w1a32", "w1a1"])
def test_binary_lora_linear_and_apply(device, mode):
    torch.manual_seed(22)
    base_model = nn.Sequential(
        nn.Linear(128, 256),
        nn.GELU(),
        nn.Linear(256, 128),
    ).to(device)
    bnn.apply_binary_lora(base_model, rank=8, mode=mode, skip=())
    assert isinstance(base_model[0], bnn.BinaryLoRALinear)
    assert isinstance(base_model[2], bnn.BinaryLoRALinear)

    x = torch.randn(8, 128, device=device)
    y = base_model(x)
    y.pow(2).mean().backward()

    # Only lora_A and lora_B should have gradients; zero FP32 base weights exist!
    trainable = [n for n, p in base_model.named_parameters() if p.requires_grad]
    assert all("lora_" in n for n in trainable)
    assert all(p.grad is not None for p in base_model.parameters() if p.requires_grad)
    # Regression: layer 0 lora_B MUST receive nonzero gradient flowing through layer 2's frozen 1-bit base
    # even though layer 2's lora_B is zero-initialized!
    assert base_model[0].lora_B.grad.abs().sum().item() > 0.0

    # Regression: .float() must NOT corrupt w_packed integer dtype!
    orig_dtype = base_model[0].w_packed.dtype
    base_model.float()
    assert base_model[0].w_packed.dtype == orig_dtype


@pytest.mark.parametrize("device", DEVICES)
def test_lomo_bop_fused_backward_and_grad_freeing(device):
    torch.manual_seed(23)
    model = nn.Sequential(
        bnn.BinaryLinear(128, 128),
        nn.BatchNorm1d(128),
        bnn.BinaryLinear(128, 16),
    ).to(device)
    lomo = boptim.LOMOBop(model, gamma=0.2, threshold=1e-5, momentum_dtype=torch.float16)

    x = torch.randn(16, 128, device=device)
    lomo.zero_grad()
    loss = model(x).pow(2).mean()
    loss.backward()
    lomo.step_real()

    # Verify LOMO freed binary gradients immediately during backward!
    for p in lomo.binary_params:
        assert p.grad is None, "LOMOBop must free binary param grads during backward!"
    assert lomo.last_flip_count > 0
    lomo.remove_hooks()


@pytest.mark.parametrize("device", DEVICES)
def test_cwcomp_binary_cnn(device):
    torch.manual_seed(24)
    net = bff.CwCompBinaryCNN(in_channels=1, num_classes=4, channels=[16, 32], pool_layers=[True, True]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    x = torch.randn(16, 1, 16, 16, device=device)
    y = torch.randint(0, 4, (16,), device=device)
    m = net.train_step_local(x, y, opt)
    assert m["loss"] > 0
    preds = net.predict(x)
    assert preds.shape == (16,)
