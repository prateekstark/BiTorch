"""Unit tests for BiTorch's 3 novel FF algorithms: #1 Bayes-FF, #2 Delta-Surprise RetNet 2.0, #3 Pure-Bit Hebbian-FF."""

import pytest
import torch

import bitorch
import bitorch.ff as bff
import bitorch.nn as bnn
import bitorch.optim as boptim

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_exp1_bayes_ff_local_training_ood_and_freeze(device):
    torch.manual_seed(0)
    # Separable 4-class dataset
    centers = torch.randn(4, 32, device=device) * 2.5
    y = torch.randint(0, 4, (128,), device=device)
    x = centers[y] + 0.5 * torch.randn(128, 32, device=device)

    net = bff.BayesFFNetwork(in_features=32, hidden_dims=[64, 64], num_classes=4).to(device)
    opt = boptim.BayesBiNN2.from_model(net.layers, lr=2e-2, lr_binary=8e-2, natural=False)
    ro_opt = torch.optim.Adam(net.readout.parameters(), lr=2e-2)

    m0 = net.train_step_local(x, y, opt, ro_opt)
    for _ in range(25):
        m_last = net.train_step_local(x, y, opt, ro_opt)

    assert m_last["g_pos"] > m_last["g_neg"], "Positive SNR goodness must exceed negative"

    # Freeze and verify both goodness prediction and fast single-pass prediction
    bitorch.freeze_model(net)
    preds_g = net.predict(x, use_packed=True)
    preds_f = net.predict_fast(x)
    assert (preds_g == y).float().mean().item() > 0.70
    assert (preds_f == y).float().mean().item() > 0.70

    # OOD confidence check: in-distribution should have higher SNR goodness than pure noise
    x_ood = torch.randn(128, 32, device=device) * 0.2
    conf_id = net.ood_confidence(x).mean().item()
    conf_ood = net.ood_confidence(x_ood).mean().item()
    assert conf_id > conf_ood


@pytest.mark.parametrize("device", DEVICES)
def test_exp2_delta_surprise_exact_and_local_trainer(device):
    torch.manual_seed(1)
    cfg = bnn.BinaryRetNetConfig(
        vocab_size=32, d_model=64, n_layers=4, n_heads=4,
        memory="delta", beta_max=2.0, short_conv=4,
        layer_type="bayes", binary_activations=False,
    )
    model = bnn.BinaryRetNetLM(cfg).to(device)

    # Verify compute_delta_surprise matches normal forward output identically!
    x = torch.randn(2, 12, 64, device=device)
    msr = model.blocks[0].retention
    bitorch.freeze_model(msr)
    with torch.no_grad():
        y_ref, _ = msr(x, mode="parallel")
        y_ds, surp = bff.compute_delta_surprise(msr, x)
    assert torch.allclose(y_ref, y_ds, atol=1e-4, rtol=1e-4)
    assert surp.shape == (2,) and (surp >= 0).all()

    # Verify block-local training reduces loss without cross-layer backprop!
    bitorch.unfreeze_model(model)
    model.train()
    trainer = bff.DeltaSurpriseRetNetTrainer(model, split_layer=2, lr=5e-3, use_bayes_opt=True)

    # Repeating structured pattern so next-token prediction is learnable
    base = torch.arange(16, device=device).unsqueeze(0).repeat(16, 1) % 16
    ids = base[:, :-1]
    targets = base[:, 1:]

    losses = []
    for _ in range(30):
        m = trainer.train_step(ids, targets)
        losses.append(m["final_loss"])
    assert losses[-1] < losses[0] * 0.6, f"Expected local convergence, got {losses[0]:.3f} -> {losses[-1]:.3f}"


@pytest.mark.parametrize("device", DEVICES)
def test_exp3_pure_bit_hebbian_ff_zero_autograd(device):
    torch.manual_seed(2)
    centers = torch.randn(4, 32, device=device) * 2.5
    y = torch.randint(0, 4, (128,), device=device)
    x = centers[y] + 0.4 * torch.randn(128, 32, device=device)

    net = bff.PureBitHebbianFFNetwork(
        in_features=32, hidden_dims=[128, 128], num_classes=4,
        beta=2.0, gamma=0.15, threshold=0.15, lr_bias=2e-2,
    ).to(device)

    # Confirm ZERO trainable nn.Parameters (pure packed 1-bit buffers, zero autograd!)
    assert len(list(net.parameters())) == 0

    total_flips = 0
    for _ in range(30):
        m = net.train_step(x, y)
        total_flips += m["flips"]

    assert total_flips > 0, "Expected in-place 1-bit weight flips"
    assert m["g_pos"] > m["g_neg"], "Positive goodness must exceed negative"
    acc = (net.predict(x) == y).float().mean().item()
    assert acc > 0.70, f"Expected >70% accuracy from zero-autograd 1-bit FF, got {acc*100:.1f}%"
