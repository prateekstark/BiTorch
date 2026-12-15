"""
Scientific Evaluation Suite for BiTorch's 3 Novel Forward-Forward / Local Binary Algorithms:
  - Experiment 1 (#1 Bayes-FF):
      Hinton FF (FP32) vs SymBa-FF (FP32) vs Bayes-FF (ours, SNR Goodness + BayesBiNN2)
      vs End-to-End Backprop on 10-Class Classification + OOD Detection AUROC!
  - Experiment 2 (#2 Delta-Surprise Local Binary RetNet 2.0):
      End-to-End BP FP32 vs All-Layer Logit-Lens Local vs Delta-Surprise Local Binary RetNet 2.0
      on Structured Sequence Modeling — Accuracy, Peak GPU Memory, Speed & Compression!
  - Experiment 3 (#3 Pure-Bit Hebbian-FF + Bop):
      C++/CUDA Zero-Autograd Pure-Bit Hebbian-FF + Bop vs PyTorch Autograd FF vs End-to-End BP
      — Training Speed, Weight Memory (1-bit packed, ZERO FP32 weights!), and Test Accuracy!
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch
import bitorch.ff as bff
import bitorch.nn as bnn
import bitorch.optim as boptim


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def compute_auroc(scores_id: torch.Tensor, scores_ood: torch.Tensor) -> float:
    """Exact AUROC (higher = better separation between ID and OOD)."""
    s_id = scores_id.detach().cpu().float()
    s_ood = scores_ood.detach().cpu().float()
    # Pairwise comparison: P(s_id > s_ood) + 0.5 * P(s_id == s_ood)
    diff = s_id.unsqueeze(1) - s_ood.unsqueeze(0)
    return ((diff > 0).float().mean() + 0.5 * (diff == 0).float().mean()).item()


# ============================================================================
# Baseline Standard Hinton FF / SymBa-FF (FP32) for Experiment 1 & 3
# ============================================================================
class FP32FFNetwork(nn.Module):
    def __init__(self, in_features, hidden_dims, num_classes, symba=False, theta=2.0, beta=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.symba = symba
        self.theta = theta
        self.beta = beta
        dims = [in_features + num_classes] + list(hidden_dims)
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def overlay(self, x, y, scale=2.0):
        return torch.cat([x, F.one_hot(y, self.num_classes).to(x.dtype) * scale], dim=-1)

    def train_step(self, x, y, opt):
        hp = self.overlay(x, y)
        y_neg = (y + torch.randint(1, self.num_classes, y.shape, device=y.device)) % self.num_classes
        hn = self.overlay(x, y_neg)
        opt.zero_grad()
        for layer in self.layers:
            zp = F.relu(layer(hp.detach()))
            zn = F.relu(layer(hn.detach()))
            gp = zp.pow(2).mean(dim=-1)
            gn = zn.pow(2).mean(dim=-1)
            if self.symba:
                loss = F.softplus(-self.beta * (gp - gn)).mean()
            else:
                loss = (F.softplus(-(gp - self.theta)) + F.softplus(gn - self.theta)).mean()
            loss.backward()
            hp = F.normalize(zp, dim=-1, eps=1e-6).detach()
            hn = F.normalize(zn, dim=-1, eps=1e-6).detach()
        opt.step()

    @torch.no_grad()
    def goodness_scores(self, x):
        B = x.size(0)
        scores = torch.zeros(B, self.num_classes, device=x.device)
        for c in range(self.num_classes):
            h = self.overlay(x, torch.full((B,), c, device=x.device, dtype=torch.long))
            gt = torch.zeros(B, device=x.device)
            for layer in self.layers:
                z = F.relu(layer(h))
                gt += z.pow(2).mean(dim=-1)
                h = F.normalize(z, dim=-1, eps=1e-6)
            scores[:, c] = gt
        return scores


# ============================================================================
# EXPERIMENT 1 & 3: Bayes-FF & Pure-Bit Hebbian-FF vs Hinton FF, SymBa-FF, BP
# ============================================================================
def run_exp1_and_exp3():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # 10-class nonlinear classification dataset + shifted/noisy OOD test set
    N_tr, N_te, D, C = 2048, 512, 128, 10
    centers = torch.randn(C, D, device=device) * 1.4
    y_tr = torch.randint(0, C, (N_tr,), device=device)
    X_tr = centers[y_tr] + torch.randn(N_tr, D, device=device) * 1.5
    y_te = torch.randint(0, C, (N_te,), device=device)
    X_te = centers[y_te] + torch.randn(N_te, D, device=device) * 1.5
    X_ood = torch.randn(N_te, D, device=device) * 1.5  # Pure OOD (no class structure)

    epochs = 25
    bs = 128
    hidden = [256, 256]

    print(f"\n{'='*96}")
    print(f" EXPERIMENTS 1 & 3: Bayes-FF & Pure-Bit Hebbian-FF vs Hinton FF, SymBa-FF, E2E BP ({device.upper()})")
    print(f"{'='*96}")
    print(f"{'Algorithm':<34}{'Train(s)':>10}{'Test Acc':>10}{'OOD AUROC':>11}{'Weight KB':>11}{'Backprop?':>12}")
    print("-" * 96)

    # 1. End-to-End BP FP32
    torch.manual_seed(0)
    bp = nn.Sequential(
        nn.Linear(D, hidden[0]), nn.ReLU(),
        nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        nn.Linear(hidden[1], C),
    ).to(device)
    opt_bp = torch.optim.AdamW(bp.parameters(), lr=3e-3)
    sync(device); t0 = time.perf_counter()
    for _ in range(epochs):
        for i in range(0, N_tr, bs):
            opt_bp.zero_grad()
            F.cross_entropy(bp(X_tr[i:i + bs]), y_tr[i:i + bs]).backward()
            opt_bp.step()
    sync(device); t_bp = time.perf_counter() - t0
    with torch.no_grad():
        logits_id = bp(X_te); logits_ood = bp(X_ood)
        acc_bp = (logits_id.argmax(-1) == y_te).float().mean().item() * 100
        auroc_bp = compute_auroc(logits_id.softmax(-1).max(-1).values, logits_ood.softmax(-1).max(-1).values)
    kb_bp = sum(p.numel() * 4 for p in bp.parameters()) / 1024
    print(f"{'End-to-End BP (FP32)':<34}{t_bp:>9.3f}s{acc_bp:>9.2f}%{auroc_bp:>11.4f}{kb_bp:>9.1f}KB{'Global BP':>12}")

    # 2. Hinton FF (FP32)
    torch.manual_seed(0)
    hff = FP32FFNetwork(D, hidden, C, symba=False).to(device)
    opt_hff = torch.optim.Adam(hff.parameters(), lr=5e-3)
    sync(device); t0 = time.perf_counter()
    for _ in range(epochs):
        for i in range(0, N_tr, bs):
            hff.train_step(X_tr[i:i + bs], y_tr[i:i + bs], opt_hff)
    sync(device); t_hff = time.perf_counter() - t0
    with torch.no_grad():
        s_id = hff.goodness_scores(X_te); s_ood = hff.goodness_scores(X_ood)
        acc_hff = (s_id.argmax(-1) == y_te).float().mean().item() * 100
        auroc_hff = compute_auroc(s_id.max(-1).values, s_ood.max(-1).values)
    kb_hff = sum(p.numel() * 4 for p in hff.parameters()) / 1024
    print(f"{'Hinton FF (FP32)':<34}{t_hff:>9.3f}s{acc_hff:>9.2f}%{auroc_hff:>11.4f}{kb_hff:>9.1f}KB{'Local Auto':>12}")

    # 3. SymBa-FF (FP32)
    torch.manual_seed(0)
    sff = FP32FFNetwork(D, hidden, C, symba=True, beta=2.0).to(device)
    opt_sff = torch.optim.Adam(sff.parameters(), lr=5e-3)
    sync(device); t0 = time.perf_counter()
    for _ in range(epochs):
        for i in range(0, N_tr, bs):
            sff.train_step(X_tr[i:i + bs], y_tr[i:i + bs], opt_sff)
    sync(device); t_sff = time.perf_counter() - t0
    with torch.no_grad():
        s_id = sff.goodness_scores(X_te); s_ood = sff.goodness_scores(X_ood)
        acc_sff = (s_id.argmax(-1) == y_te).float().mean().item() * 100
        auroc_sff = compute_auroc(s_id.max(-1).values, s_ood.max(-1).values)
    print(f"{'SymBa-FF (FP32)':<34}{t_sff:>9.3f}s{acc_sff:>9.2f}%{auroc_sff:>11.4f}{kb_hff:>9.1f}KB{'Local Auto':>12}")

    # 4. #1 Bayes-FF (ours: SNR Goodness + BayesBiNN2 + 1-Bit Packed MAP!)
    torch.manual_seed(0)
    bff_net = bff.BayesFFNetwork(D, hidden, C, binary_activations=True, snr_eps=0.25, beta=2.0).to(device)
    opt_bff = boptim.BayesBiNN2.from_model(bff_net.layers, lr=1e-2, lr_binary=4e-2, natural=False)
    ro_opt = torch.optim.Adam(bff_net.readout.parameters(), lr=1e-2)
    sync(device); t0 = time.perf_counter()
    for _ in range(epochs):
        for i in range(0, N_tr, bs):
            bff_net.train_step_local(X_tr[i:i + bs], y_tr[i:i + bs], opt_bff, ro_opt)
    sync(device); t_bff = time.perf_counter() - t0
    with torch.no_grad():
        auroc_bff = compute_auroc(bff_net.ood_confidence(X_te), bff_net.ood_confidence(X_ood))
        bitorch.freeze_model(bff_net)
        acc_bff = (bff_net.predict(X_te, use_packed=True) == y_te).float().mean().item() * 100
    kb_bff = sum(l.linear.packed_weight_bytes() for l in bff_net.layers) / 1024
    print(f"{'#1 Bayes-FF (ours, 1-bit MAP)':<34}{t_bff:>9.3f}s{acc_bff:>9.2f}%{auroc_bff:>11.4f}{kb_bff:>9.1f}KB{'Local Auto':>12}")

    # 5. #3 Pure-Bit Hebbian-FF + Bop (ours: ZERO autograd, ZERO FP32 weights, C++/CUDA bitwise XOR!)
    torch.manual_seed(0)
    pff = bff.PureBitHebbianFFNetwork(D, hidden, C, beta=2.0, gamma=0.12, threshold=0.18, lr_bias=2e-2).to(device)
    sync(device); t0 = time.perf_counter()
    flips = 0
    for _ in range(epochs):
        for i in range(0, N_tr, bs):
            m = pff.train_step(X_tr[i:i + bs], y_tr[i:i + bs])
            flips += m["flips"]
    sync(device); t_pff = time.perf_counter() - t0
    with torch.no_grad():
        acc_pff = (pff.predict(X_te) == y_te).float().mean().item() * 100
        # Compute OOD score using max goodness
        def pff_conf(xin):
            B = xin.size(0)
            sc = torch.zeros(B, C, device=device)
            for c in range(C):
                h = pff.overlay_label(xin, torch.full((B,), c, device=device, dtype=torch.long))
                gt = torch.zeros(B, device=device)
                for l in pff.layers:
                    g, h = l(h)
                    gt += g
                sc[:, c] = gt
            return sc.max(-1).values
        auroc_pff = compute_auroc(pff_conf(X_te), pff_conf(X_ood))
    kb_pff = pff.weight_memory_bytes() / 1024
    print(f"{'#3 Pure-Bit Hebbian-FF (0-grad!)':<34}{t_pff:>9.3f}s{acc_pff:>9.2f}%{auroc_pff:>11.4f}{kb_pff:>9.1f}KB{'ZERO GRAD!':>12}")
    print(f"   -> Pure-Bit Hebbian-FF flipped {flips:,} packed bits in-place | {t_hff/t_pff:.2f}x faster than Hinton FF | {kb_hff/kb_pff:.1f}x smaller weights!")


# ============================================================================
# EXPERIMENT 2: Delta-Surprise Local Binary RetNet 2.0 vs E2E BP & Naive Lens
# ============================================================================
def run_exp2_delta_retnet():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(123)

    # Structured Associative-Recall / Markov Sequence Task (vocab=32, seq_len=32)
    # Each sequence repeats key->value pairs so Delta-Rule memory can recall them!
    V, T = 32, 32
    N_tr, N_te = 512, 128

    def make_recall_data(N):
        # 8 random key-value pairs per sequence, repeated twice -> exact recall on 2nd half!
        keys = torch.arange(0, 16, 2, device=device).unsqueeze(0).repeat(N, 1)  # 8 keys
        vals = torch.randint(16, 32, (N, 8), device=device)                    # 8 random values
        pairs = torch.stack([keys, vals], dim=-1).reshape(N, 16)               # [N, 16]
        # Second half queries the same keys in shuffled order
        perm = torch.stack([torch.randperm(8, device=device) for _ in range(N)])
        q_keys = keys.gather(1, perm)
        q_vals = vals.gather(1, perm)
        queries = torch.stack([q_keys, q_vals], dim=-1).reshape(N, 16)
        seq = torch.cat([pairs, queries], dim=1)  # [N, 32]
        return seq[:, :-1], seq[:, 1:]

    X_tr, Y_tr = make_recall_data(N_tr)
    X_te, Y_te = make_recall_data(N_te)

    epochs = 20
    bs = 64

    print(f"\n{'='*96}")
    print(f" EXPERIMENT 2: Delta-Surprise Local Binary RetNet 2.0 (4-Layer, Delta+Conv4, {device.upper()})")
    print(f"{'='*96}")
    print(f"{'Method':<38}{'Train(s)':>10}{'Val Loss':>10}{'Recall Acc':>12}{'Peak VRAM':>11}{'Weight MB':>11}")
    print("-" * 96)

    def eval_recall(model):
        model.eval()
        with torch.no_grad():
            logits, loss, _ = model(X_te, targets=Y_te, mode="parallel")
            # Evaluate recall accuracy on the value positions in the second half (indices 16, 18, ..., 30)
            val_pos = torch.arange(16, 31, 2, device=device)
            preds = logits[:, val_pos].argmax(-1)
            acc = (preds == Y_te[:, val_pos]).float().mean().item() * 100.0
        return loss.item(), acc

    # 1. End-to-End BP FP32 RetNet 2.0
    torch.manual_seed(0)
    cfg_fp32 = bnn.BinaryRetNetConfig(
        vocab_size=V, d_model=128, n_layers=4, n_heads=4,
        memory="delta", beta_max=2.0, short_conv=4, layer_type="fp32", binary_activations=False,
    )
    m_bp = bnn.BinaryRetNetLM(cfg_fp32).to(device)
    opt_bp = torch.optim.AdamW(m_bp.parameters(), lr=3e-3)
    if device == "cuda": torch.cuda.reset_peak_memory_stats()
    sync(device); t0 = time.perf_counter()
    for _ in range(epochs):
        m_bp.train()
        for i in range(0, N_tr, bs):
            opt_bp.zero_grad()
            _, loss, _ = m_bp(X_tr[i:i + bs], targets=Y_tr[i:i + bs], mode="parallel")
            loss.backward()
            opt_bp.step()
    sync(device); t_bp = time.perf_counter() - t0
    peak_bp = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    loss_bp, acc_bp = eval_recall(m_bp)
    mb_bp = bitorch.model_memory_stats(m_bp)["packed_mb"]
    print(f"{'End-to-End BP FP32 RetNet 2.0':<38}{t_bp:>9.3f}s{loss_bp:>10.3f}{acc_bp:>11.2f}%{peak_bp:>9.1f}MB{mb_bp:>9.3f}MB")

    # 2. All-Layer Naive Logit-Lens Local Binary RetNet 2.0 (split_layer=0)
    torch.manual_seed(0)
    cfg_bin = bnn.BinaryRetNetConfig(
        vocab_size=V, d_model=128, n_layers=4, n_heads=4,
        memory="delta", beta_max=2.0, short_conv=4, layer_type="bayes", binary_activations=False,
    )
    m_lens = bnn.BinaryRetNetLM(cfg_bin).to(device)
    tr_lens = bff.DeltaSurpriseRetNetTrainer(m_lens, split_layer=0, lr=5e-3, use_bayes_opt=True)
    if device == "cuda": torch.cuda.reset_peak_memory_stats()
    sync(device); t0 = time.perf_counter()
    for _ in range(epochs):
        for i in range(0, N_tr, bs):
            tr_lens.train_step(X_tr[i:i + bs], Y_tr[i:i + bs])
    sync(device); t_lens = time.perf_counter() - t0
    peak_lens = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    bitorch.freeze_model(m_lens)
    loss_lens, acc_lens = eval_recall(m_lens)
    mb_lens = bitorch.model_memory_stats(m_lens)["packed_mb"]
    print(f"{'All-Layer Logit-Lens Local (Binary)':<38}{t_lens:>9.3f}s{loss_lens:>10.3f}{acc_lens:>11.2f}%{peak_lens:>9.1f}MB{mb_lens:>9.3f}MB")

    # 3. #2 Delta-Surprise Local Binary RetNet 2.0 (ours: split_layer=2)
    torch.manual_seed(0)
    m_ds = bnn.BinaryRetNetLM(cfg_bin).to(device)
    tr_ds = bff.DeltaSurpriseRetNetTrainer(m_ds, split_layer=2, beta_ff=4.0, pred_weight=0.3, lr=5e-3, use_bayes_opt=True)
    if device == "cuda": torch.cuda.reset_peak_memory_stats()
    sync(device); t0 = time.perf_counter()
    for _ in range(epochs):
        for i in range(0, N_tr, bs):
            tr_ds.train_step(X_tr[i:i + bs], Y_tr[i:i + bs])
    sync(device); t_ds = time.perf_counter() - t0
    peak_ds = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    bitorch.freeze_model(m_ds)
    loss_ds, acc_ds = eval_recall(m_ds)
    mb_ds = bitorch.model_memory_stats(m_ds)["packed_mb"]
    print(f"{'#2 Delta-Surprise Local RetNet (ours)':<38}{t_ds:>9.3f}s{loss_ds:>10.3f}{acc_ds:>11.2f}%{peak_ds:>9.1f}MB{mb_ds:>9.3f}MB")


if __name__ == "__main__":
    run_exp1_and_exp3()
    run_exp2_delta_retnet()
