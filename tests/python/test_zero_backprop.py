"""Tests for zero-autograd training: bop_flip_packed, BiLOZO, and BiPEPITA."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch
import bitorch.functional as BF
import bitorch.nn as bnn
import bitorch.optim as boptim
import bitorch.ff as bff


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_bop_flip_packed_exact_semantics(device):
    torch.manual_seed(0)
    rows, cols = 16, 73  # non-multiple of 32/64 to exercise tail bits
    w_init = torch.randn(rows, cols, device=device)
    w_packed = BF.pack_bits(w_init)
    w_before = BF.unpack_bits(w_packed, cols)
    momentum = torch.zeros(rows, cols, device=device)

    # Gradient aligned with w_before should flip all bits when gamma*1.0 >= threshold
    delta_w = w_before.clone()
    flips = BF.bop_flip_packed(
        w_packed, momentum, delta_w, cols, gamma=0.5, threshold=0.25
    )
    w_after = BF.unpack_bits(w_packed, cols)

    assert flips == rows * cols
    assert torch.allclose(w_after, -w_before)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("hizoo", [False, True])
def test_bilozo_zero_autograd_and_convergence(device, hizoo):
    torch.manual_seed(42)
    centers = torch.randn(4, 32, device=device) * 2.0
    y = torch.arange(4, device=device).repeat_interleave(16)
    x = centers[y] + 0.3 * torch.randn(64, 32, device=device)

    # 1-bit packed frozen base + BinaryLoRA adapters
    model = nn.Sequential(
        bnn.BinaryLoRALinear(32, 48, rank=4, mode="w1a8", device=device),
        nn.ReLU(),
        bnn.BinaryLoRALinear(48, 4, rank=4, mode="w1a8", device=device),
    )

    opt = boptim.BiLOZO(
        model.parameters(),
        lr=5e-3,
        eps=1e-3,
        rank=4,
        lazy_interval=15,
        momentum=0.5,
        hizoo=hizoo,
        seed=123,
    )

    def closure():
        return F.cross_entropy(model(x), y)

    with torch.no_grad():
        loss_init = float(closure().item())

    for _ in range(150):
        opt.step(closure)

    with torch.no_grad():
        loss_final = float(closure().item())

    # Zero autograd: no parameter should ever have .grad populated
    for p in model.parameters():
        assert p.grad is None

    assert loss_final < loss_init * 0.75, f"Expected loss drop, got {loss_init:.3f} -> {loss_final:.3f}"
    assert opt.state_memory_bytes() > 0


@pytest.mark.parametrize("device", DEVICES)
def test_bilozo_binary_retnet_lora(device):
    torch.manual_seed(7)
    cfg = bnn.BinaryRetNetConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=2,
        value_factor=1,
        ffn_mult=2,
        dropout=0.0,
    )
    model = bnn.BinaryRetNetLM(cfg).to(device)
    bnn.apply_binary_lora(model, rank=4, mode="w1a8")
    model.eval()  # disable any stochasticity

    # Train only LoRA adapters + lm_head with zero autograd
    trainable = [p for n, p in model.named_parameters() if "lora_" in n or "lm_head" in n]
    assert len(trainable) > 0

    tokens = torch.randint(0, 64, (4, 16), device=device)
    inp, tgt = tokens[:, :-1], tokens[:, 1:]

    opt = boptim.BiLOZO(trainable, lr=1e-2, eps=1e-3, rank=4, lazy_interval=20, seed=99)

    def closure():
        logits, _, _ = model(inp)
        return F.cross_entropy(logits.reshape(-1, cfg.vocab_size), tgt.reshape(-1))

    with torch.no_grad():
        l0 = float(closure().item())

    for _ in range(40):
        opt.step(closure)

    with torch.no_grad():
        l1 = float(closure().item())

    for p in model.parameters():
        assert p.grad is None

    assert l1 < l0, f"Expected RetNet Bi-LOZO loss to decrease: {l0:.3f} -> {l1:.3f}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["w1a8", "w1a32"])
def test_bipepita_zero_params_and_convergence(device, mode):
    torch.manual_seed(0)
    num_classes = 4
    in_dim = 32
    centers = torch.randn(num_classes, in_dim, device=device) * 2.5
    y = torch.arange(num_classes, device=device).repeat_interleave(40)
    x = centers[y] + 0.4 * torch.randn(y.size(0), in_dim, device=device)

    net = bff.BiPEPITANetwork(
        in_features=in_dim,
        hidden_dims=[64],
        num_classes=num_classes,
        mode=mode,
        feedback_scale=0.1,
        gamma=0.1,
        threshold=1e-3,
        lr_bias=2e-2,
    ).to(device)

    # Zero nn.Parameters (pure 1-bit packed buffers + Bop momentum)
    assert len(list(net.parameters())) == 0
    assert net.weight_memory_bytes() > 0

    # Dtype safety on _apply()
    expected_dtype = torch.int32 if device == "cuda" else torch.int64
    net.float()
    for layer in net.layers:
        assert layer.w_packed.dtype == expected_dtype

    total_flips = 0
    for _ in range(80):
        metrics = net.train_step(x, y)
        total_flips += metrics["flips"]

    assert total_flips > 0
    preds = net.predict(x)
    acc = float((preds == y).float().mean().item())
    assert acc >= 0.85, f"Expected Bi-PEPITA ({mode}) accuracy >= 0.85, got {acc:.3f}"
