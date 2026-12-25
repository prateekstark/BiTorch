"""Kernels vs. straightforward FP32 references across block borders, tails, and thread counts."""

import itertools

import pytest
import torch
import torch.nn.functional as F

import bitorch.functional as BF


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# CPU kernels switch code paths at M = 4 / 6 / 16 / 128, work on 8 or 32 output rows at a time,
# and split K into 32 / 64-bit words and 512 / 2048-bit chunks.
SHAPES = [
    *itertools.product((1, 3, 6, 17), (1, 9, 33), (1, 63, 100)),
    *itertools.product((2, 5, 16, 19), (31, 32, 40), (64, 511, 513)),
    (1, 64, 2049), (7, 65, 2112), (18, 70, 4160), (130, 35, 129), (257, 8, 70), (4, 500, 640),
]


def ref_sign(x):
    return torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))


@pytest.fixture(params=[1, 3, None], ids=["1thread", "3threads", "default"])
def threads(request):
    before = torch.get_num_threads()
    torch.set_num_threads(request.param or before)
    yield
    torch.set_num_threads(before)


def problem(shape, device, seed=0):
    M, N, K = shape
    gen = torch.Generator().manual_seed(seed + M * 7919 + N * 31 + K)
    draw = lambda *s: torch.randn(*s, generator=gen).to(device)
    return draw(M, K), draw(N, K), draw(N), draw(N)


def quantize(x):
    scale = x.abs().amax(-1, keepdim=True) / 127.0
    return torch.round(x * (127.0 / x.abs().amax(-1, keepdim=True))).clamp(-127, 127), scale


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scaled", [True, False])
def test_linear_kernels_match_reference(device, scaled, threads):
    for shape in SHAPES:
        x, w, alpha, bias = problem(shape, device)
        K = shape[2]
        bits, sw = BF.pack_bits(w), ref_sign(w)
        extra = (alpha, bias) if scaled else ()
        finish = (lambda y: y * alpha + bias) if scaled else (lambda y: y)
        tol = dict(rtol=1e-5, atol=2e-5 * K**0.5 + 1e-6 * K)

        got = BF.bgemm(BF.pack_bits(x), bits, K, *extra)
        assert torch.allclose(got, finish(ref_sign(x) @ sw.t()), **tol), ("w1a1", shape)

        got = BF.w1a32_linear_packed(x, bits, K, *extra)
        assert torch.allclose(got, finish(x @ sw.t()), **tol), ("w1a32", shape)

        q, scale = quantize(x)
        got = BF.w1a8_linear_packed(x, bits, K, *extra)
        # A tie in round() may land either way depending on the FP32 scale: allow one step.
        slack = 0.0 if device == "cpu" else float(scale.max() * alpha.abs().max() * 2)
        assert torch.allclose(got, finish((q @ sw.t()) * scale), rtol=1e-5, atol=tol["atol"] + slack), ("w1a8", shape)


def test_w1a8_is_exact_at_extreme_activations():
    """All-saturated groups hit the largest table entries (4 * 127)."""
    K = 4096
    x = torch.where(torch.rand(20, K) < 0.5, 1.0, -1.0)
    for w in (x[:3], -x[:3], torch.ones(40, K), -torch.ones(40, K)):
        got = BF.w1a8_linear_packed(x, BF.pack_bits(w), K)
        assert torch.allclose(got, x @ ref_sign(w).t(), rtol=1e-5)
    assert torch.equal(BF.w1a8_linear_packed(torch.zeros(5, K), BF.pack_bits(w), K), torch.zeros(5, 40))


@pytest.mark.parametrize("K", [4096, 70000])
def test_w1a1_counters_do_not_overflow(K):
    x = torch.randn(9, K)
    got = BF.bgemm(BF.pack_bits(x), BF.pack_bits(torch.cat([x, -x])), K)
    assert torch.equal(got.diagonal(), torch.full((9,), float(K)))
    assert torch.equal(got[:, 9:].diagonal(), torch.full((9,), -float(K)))


CONVS = [
    # B, Cin, Cout, H, W, kernel, stride, padding, dilation
    (1, 3, 8, 7, 9, (3, 3), (1, 1), (1, 1), (1, 1)),
    (2, 64, 33, 8, 5, (3, 3), (2, 1), (1, 0), (1, 1)),
    (5, 32, 16, 9, 9, (3, 3), (1, 1), (2, 2), (2, 2)),
    (4, 100, 40, 6, 6, (1, 1), (1, 1), (0, 0), (1, 1)),
    (3, 128, 64, 10, 4, (5, 1), (1, 2), (2, 0), (1, 1)),
    (9, 65, 31, 5, 5, (2, 3), (1, 1), (1, 2), (1, 2)),
    (6, 192, 128, 12, 12, (3, 3), (1, 1), (1, 1), (1, 1)),
    (1, 1, 1, 1, 1, (1, 1), (1, 1), (0, 0), (1, 1)),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cfg", CONVS, ids=str)
def test_conv_matches_reference(device, cfg, threads):
    B, cin, cout, H, W, k, s, p, d = cfg
    torch.manual_seed(0)
    x = torch.randn(B, cin, H, W, device=device)
    w = torch.randn(cout, cin, *k, device=device)
    bias = torch.randn(cout, device=device)
    for scale in (True, False):
        got = BF.binary_conv2d(x, w, bias, s, p, d, weight_scale=scale)
        alpha = w.abs().mean((1, 2, 3)) if scale else torch.ones(cout, device=device)
        want = F.conv2d(ref_sign(x), ref_sign(w), None, s, p, d) * alpha.view(-1, 1, 1) + bias.view(-1, 1, 1)
        assert torch.allclose(got, want, rtol=1e-4, atol=2e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ste", ["clipped", "approx_sign", "identity", "tanh"])
@pytest.mark.parametrize("scale", [True, False])
def test_linear_gradients_match_reference(device, ste, scale):
    for M, N, K in [(1, 1, 1), (5, 40, 70), (64, 33, 129), (130, 257, 300), (3, 600, 64)]:
        x, w, _, bias = problem((M, N, K), device)
        seed = torch.randn(M, N, device=device)
        x.requires_grad_(), w.requires_grad_(), bias.requires_grad_()
        (BF.binary_linear(x, w, bias, scale, ste) * seed).sum().backward()

        x2, w2, b2 = (t.detach().clone().requires_grad_() for t in (x, w, bias))
        alpha = w2.detach().abs().mean(1) if scale else 1.0
        # Latent weights get the straight-through gradient; activations get the STE derivative.
        w_bin = w2 + (ref_sign(w2) - w2).detach()
        ((BF.sign_ste(x2, ste) @ w_bin.t() * alpha + b2) * seed).sum().backward()
        for name, a, b in (("x", x, x2), ("w", w, w2), ("bias", bias, b2)):
            assert torch.allclose(a.grad, b.grad, rtol=1e-4, atol=1e-3), (name, M, N, K)


@pytest.mark.parametrize("device", DEVICES)
def test_packed_linear_vjp(device):
    for M, N, K in [(1, 1, 1), (3, 70, 65), (20, 129, 300)]:
        _, w, alpha, _ = problem((M, N, K), device)
        g = torch.randn(2, M, N, device=device)
        got = BF.packed_linear_vjp(g, BF.pack_bits(w), K, alpha)
        assert torch.allclose(got, (g * alpha) @ ref_sign(w), rtol=1e-4, atol=1e-3)


def test_empty_batches():
    w = BF.pack_bits(torch.randn(8, 64))
    for fn in (BF.binary_linear_packed, BF.w1a8_linear_packed, BF.w1a32_linear_packed):
        assert fn(torch.empty(0, 64), w, 64).shape == (0, 8)
    out = BF.binary_conv2d(torch.empty(0, 4, 5, 5), torch.randn(8, 4, 3, 3), padding=1)
    assert out.shape == (0, 8, 5, 5)


def test_kernels_inside_parallel_callers():
    """Concurrent callers (e.g. the HTTP server's threads) must not share scratch memory."""
    from concurrent.futures import ThreadPoolExecutor

    problems = [problem((m, 70, 300), "cpu", seed=m) for m in range(1, 25)]

    def run(p):
        x, w, alpha, bias = p
        bits = BF.pack_bits(w)
        return [f(x, bits, 300, alpha, bias) for f in
                (BF.binary_linear_packed, BF.w1a8_linear_packed, BF.w1a32_linear_packed)]

    want = [run(p) for p in problems]
    with ThreadPoolExecutor(8) as pool:
        for _ in range(5):
            for a, b in zip(pool.map(run, problems), want):
                assert all(torch.allclose(u, v, atol=1e-4) for u, v in zip(a, b))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 33, 16), (2, 64, 17), (3, 257, 70), (1, 300, 576),
                                   (5, 31, 1023), (2, 40, 1025), (1, 65, 5000)])
def test_int8_linear(device, shape):
    M, N, K = shape
    torch.manual_seed(M * N + K)
    x = torch.randn(M, K, device=device)
    w = torch.randn(N, K, device=device)
    q, scale = BF.quantize_int8(w)
    # Exact INT8 weights, reconstructed independently of the packed layout.
    w8 = (w / (w.abs().amax(1, keepdim=True) / 127)).round() * (w.abs().amax(1, keepdim=True) / 127)
    assert (w8 - w).abs().max() <= w.abs().max() / 127 * 0.51
    want = x.double() @ w8.double().T
    bound = 2e-3 * x.norm() * w.norm(dim=1).max()
    assert (BF.int8_linear(x, q, scale, K) - want).abs().max() <= bound


@pytest.mark.parametrize("device", DEVICES)
def test_int8_linear_extremes(device):
    K = 5000  # every product at its maximum: the 32-bit sums must not overflow
    w = torch.ones(3, K, device=device)
    w[1] = -1.0
    w[2] = 0.0
    out = BF.int8_linear(torch.full((1, K), 7.0, device=device), *BF.quantize_int8(w), K)
    assert torch.allclose(out, torch.tensor([[7.0 * K, -7.0 * K, 0.0]], device=device), rtol=1e-3)
    assert not BF.int8_linear(torch.zeros(2, K, device=device), *BF.quantize_int8(w), K).any()
    bad = torch.ones(1, K, device=device)
    bad[0, 7] = float("nan")
    assert BF.int8_linear(bad, *BF.quantize_int8(w), K).isnan().all()


def test_int8_linear_shapes_and_checks():
    w = torch.randn(20, 24)
    q, scale = BF.quantize_int8(w)
    x = torch.randn(2, 3, 24)
    out = BF.int8_linear(x, q, scale, 24)
    assert out.shape == (2, 3, 20)
    assert torch.equal(out[1], BF.int8_linear(x[1], q, scale, 24))
    assert BF.int8_linear(x[:0], q, scale, 24).shape == (0, 3, 20)
    for args in [(x[..., :23], q, scale, 24), (x[..., :23], q, scale, 23 + 24), (x, q, scale[:-1], 24),
                 (x, q[:, :16], scale, 24), (x, q.int(), scale, 24)]:
        with pytest.raises(RuntimeError):
            BF.int8_linear(*args)
