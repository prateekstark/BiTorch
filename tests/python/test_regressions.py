"""Regression tests: silent wrong results, stale caches, and unchecked kernel arguments."""

import copy
import json
import threading
import urllib.error
import urllib.request

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import bitorch
import bitorch.functional as BF
import bitorch.nn as bnn
import bitorch.optim as boptim
from bitorch.hf.convert import distill_1bit, quantize_model_1bit
from bitorch.hf.llama import BitLlamaConfig, BitLlamaForCausalLM
from bitorch.hf.packed_linear import PackedBitLinear
from bitorch.hf.server import create_server


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def ref_sign(x):
    return torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))


LAYERS = {
    "linear": (lambda: bnn.BinaryLinear(70, 24), (3, 70)),
    "conv": (lambda: bnn.BinaryConv2d(20, 24, 3, padding=1), (2, 20, 6, 6)),
    "ste": (lambda: bnn.STEBinaryLinear(70, 24, bias=True), (3, 70)),
    "ste_conv": (lambda: bnn.STEBinaryConv2d(20, 24, 3, binary_activations=True), (2, 20, 6, 6)),
    "bayes": (lambda: bnn.BayesBinaryLinear(70, 24), (3, 70)),
}


def make(kind, device="cpu"):
    build, shape = LAYERS[kind]
    layer = build().to(device).eval()
    if isinstance(layer, bnn.BayesBinaryMixin):
        layer.mode = "map"
    return layer, torch.randn(shape, device=device)


# ---------------------------------------------------------------- packed cache
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", LAYERS)
@pytest.mark.parametrize("how", ["load_state_dict", "in_place", "reassign"])
def test_packed_cache_follows_weight_updates(device, kind, how):
    layer, x = make(kind, device)
    latent = "lam" if kind == "bayes" else "weight"
    with torch.no_grad():
        layer(x)  # fills the cache
        if how == "load_state_dict":
            layer.load_state_dict(make(kind, device)[0].state_dict())
        elif how == "in_place":
            getattr(layer, latent).neg_()
        else:
            setattr(layer, latent, nn.Parameter(torch.randn_like(getattr(layer, latent))))
        got = layer(x)
        layer.unfreeze()
        assert torch.equal(got, layer(x))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", LAYERS)
@pytest.mark.parametrize("then", ["grad", "move", "train", "resave", "unpack"])
def test_load_packed_keeps_weights(tmp_path, device, kind, then):
    layer, x = make(kind, device)
    path = str(tmp_path / "m.bitorch")
    with torch.no_grad():
        want = layer(x)
    bitorch.save_packed(layer, path)

    fresh = make(kind, device)[0]
    bitorch.load_packed(fresh, path, unpack_weights=(then == "unpack"))
    if then == "move":
        fresh.to("cpu").to(device)
    elif then in ("train", "unpack"):
        fresh.train()
    elif then == "resave":
        bitorch.save_packed(fresh, path)
        fresh = make(kind, device)[0]
        bitorch.load_packed(fresh, path)
    if then == "grad":
        got = fresh(x)
        got.sum().backward()
    else:
        with torch.no_grad():
            got = fresh(x)
    assert torch.allclose(got, want, atol=1e-3, rtol=1e-4)


def test_load_packed_rejects_mismatched_model(tmp_path):
    path = str(tmp_path / "m.bitorch")
    bitorch.save_packed(nn.Sequential(bnn.BinaryLinear(64, 8), nn.Linear(8, 2)), path)
    with pytest.raises(RuntimeError, match="does not match"):
        bitorch.load_packed(nn.Sequential(bnn.BinaryLinear(64, 8)), path)
    with pytest.raises(RuntimeError, match="shape"):
        bitorch.load_packed(nn.Sequential(bnn.BinaryLinear(32, 8), nn.Linear(8, 2)), path)


def test_load_packed_does_not_unpickle_arbitrary_objects(tmp_path):
    path = str(tmp_path / "m.bitorch")

    class Payload:
        def __reduce__(self):
            return (pytest.fail, ("checkpoint executed code on load",))

    torch.save({"packed_layers": {}, "fp32_state": {}, "metadata": Payload()}, path)
    with pytest.raises(Exception, match="[Ww]eights"):
        bitorch.load_packed(nn.Linear(1, 1), path)


@pytest.mark.parametrize("cols", [1, 31, 32, 33, 64, 65, 96, 128])
def test_repack_bits_matches_unpack_pack(cols):
    x = torch.randn(5, cols)
    cpu = BF.pack_bits(x)
    words32 = cpu.view(torch.int32)[:, : (cols + 31) // 32]
    assert torch.equal(BF.repack_bits(words32, cols, "cpu"), cpu)
    if torch.cuda.is_available():
        gpu = BF.repack_bits(cpu, cols, "cuda")
        assert torch.equal(gpu, BF.pack_bits(x.cuda()))
        assert torch.equal(BF.repack_bits(gpu, cols, "cpu"), cpu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_packed_state_dict_is_portable_between_devices():
    src = PackedBitLinear(70, 9).cuda()
    dst = PackedBitLinear(70, 9)
    dst.load_state_dict(src.state_dict())
    x = torch.randn(4, 70)
    assert torch.allclose(dst(x), src(x.cuda()).cpu(), atol=1e-3)


# ---------------------------------------------------------------- conversion
def test_convert_model_preserves_mode_sharing_and_root():
    assert isinstance(bitorch.convert_model(nn.Linear(4, 4)), bnn.BinaryLinear)

    shared = nn.Linear(8, 8)
    model = nn.Sequential(shared, nn.ReLU(), shared).eval()
    shared.weight.requires_grad_(False)
    bitorch.convert_model(model, keep_first_last=False)
    assert isinstance(model[0], bnn.BinaryLinear) and model[0] is model[2]
    assert not model[0].training and not model[0].weight.requires_grad


def test_convert_model_conv_padding():
    model = nn.Sequential(
        nn.Conv2d(4, 4, 3, padding="same"),
        nn.Conv2d(4, 4, 2, padding="same"),  # asymmetric: cannot be represented
        nn.Conv2d(4, 4, 3, padding=1, padding_mode="reflect"),
        nn.Conv2d(4, 4, 3, padding=1, groups=2),
    )
    bitorch.convert_model(model, keep_first_last=False)
    assert [type(m) for m in model] == [bnn.BinaryConv2d] + [nn.Conv2d] * 3
    assert model[0].padding == (1, 1)
    assert model(torch.randn(1, 4, 5, 5)).shape == (1, 4, 5, 5)


@pytest.mark.parametrize("convert", [
    lambda m: bitorch.convert_model(m, keep_first_last=False),
    lambda m: bnn.ste_binarize(m, ste="identity"),
    lambda m: quantize_model_1bit(m, mode="w1a32"),
])
def test_converted_transformer_layer_is_binary_in_eval(convert):
    model = nn.TransformerEncoderLayer(32, 2, 64, dropout=0.0, batch_first=True)
    convert(model)
    assert type(model.self_attn.out_proj).__name__ == "NonDynamicallyQuantizableLinear"
    x = torch.randn(2, 5, 32)
    want = model.train()(x)
    with torch.no_grad():
        got = model.eval()(x)
    assert torch.allclose(got, want, atol=1e-3)


@pytest.mark.parametrize("cls", [bnn.BinaryLoRALinear, PackedBitLinear])
@pytest.mark.parametrize("kind", ["ste", "bayes"])
def test_packing_uses_learned_alpha(cls, kind):
    layer, x = make(kind)
    with torch.no_grad():
        layer.alpha.uniform_(0.5, 2.0)
        want = layer(x)
        got = cls.from_linear(layer, mode="w1a32")(x)
    assert torch.allclose(got, want, atol=1e-3)


# ---------------------------------------------------------------- dtypes
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
@pytest.mark.parametrize("kind", ["linear", "conv"])
def test_non_float32_modules_train_and_eval(dtype, kind):
    layer, x = make(kind)
    layer, x = layer.to(dtype), x.to(dtype).requires_grad_()
    y = layer(x)
    y.sum().backward()
    assert y.dtype == x.grad.dtype == layer.weight.grad.dtype == dtype
    with torch.no_grad():
        assert torch.allclose(layer(x), y, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_training(device):
    model = nn.Sequential(nn.Linear(16, 16), bnn.BinaryLinear(16, 16), nn.Linear(16, 4)).to(device)
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    with torch.autocast(device, dtype=dtype):
        loss = model(torch.randn(8, 16, device=device)).float().pow(2).mean()
    loss.backward()
    assert model[1].weight.grad.dtype == torch.float32
    assert model[0].weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- argument checks
def test_kernels_reject_out_of_bounds_shapes():
    w = BF.pack_bits(torch.randn(8, 64))
    x = torch.randn(2, 64)
    with pytest.raises(RuntimeError, match="words per row"):
        BF.bgemm(w, w, 256)
    for fn in (BF.binary_linear_packed, BF.w1a8_linear_packed, BF.w1a32_linear_packed):
        with pytest.raises(RuntimeError, match="alpha has"):
            fn(x, w, 64, torch.ones(2))
        with pytest.raises(RuntimeError, match="words per row"):
            fn(torch.randn(2, 256), w, 256)
    with pytest.raises(RuntimeError, match="out_channels"):
        BF.binary_conv2d_packed(torch.randn(1, 64, 4, 4), w, 64, 1)
    with pytest.raises(RuntimeError, match="words per row"):
        BF.unpack_bits(w, 256)
    with pytest.raises(RuntimeError, match="larger than the padded input"):
        BF.binary_conv2d(torch.randn(1, 4, 2, 2), torch.randn(4, 4, 3, 3), stride=2)


def test_unknown_ste_is_an_error():
    with pytest.raises(ValueError, match="Unknown STE"):
        BF.sign_ste(torch.zeros(1), "cliped")


# ---------------------------------------------------------------- optimizers
def test_deepcopied_models_keep_binary_param_handling():
    model = copy.deepcopy(nn.Sequential(bnn.BayesBinaryLinear(8, 8), nn.Linear(8, 2)))
    opt = boptim.BayesBiNN2.from_model(model)
    binary = [p for g in opt.param_groups if g["binary"] for p in g["params"]]
    assert len(binary) == 1 and binary[0] is model[0].lam

    ste = copy.deepcopy(bnn.STEBinaryLinear(8, 8))
    with torch.no_grad():
        ste.weight.fill_(5.0)
    boptim.clip_ste_weights(ste)
    assert ste.weight.max() == 1.0


def test_bilozo_hizoo_update_uses_the_perturbation_it_measured():
    """With several samples, each update direction must be the one that was evaluated."""
    p = nn.Parameter(torch.zeros(6, 5))
    opt = boptim.BiLOZO([p], lr=1.0, rank=2, hizoo=True, hizoo_alpha=0.5, num_samples=3, seed=1)
    evals = []

    def closure():
        evals.append(p.detach().clone())
        return (p.sum() + p.pow(2).sum() * 50.0).item()

    opt.step(closure)
    expected = torch.zeros_like(p)
    for i in range(3):
        plus, minus = evals[1 + 2 * i], evals[2 + 2 * i]
        g = (plus.sum() + plus.pow(2).sum() * 50 - minus.sum() - minus.pow(2).sum() * 50) / (2 * opt.eps)
        expected -= g.clamp(-10, 10) * (plus - minus) / (2 * opt.eps) / 3
    assert torch.allclose(p.detach(), expected, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------- HF toolkit
def tiny_cfg(**kw):
    base = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1)
    return BitLlamaConfig(**{**base, **kw})


@pytest.mark.parametrize("mode", ["w1a8", "w1a1"])
def test_bayes_distillation_of_packed_model(tmp_path, mode):
    torch.manual_seed(0)
    model = BitLlamaForCausalLM(tiny_cfg(quant_mode=mode))
    before = model.layers[0].mlp.up_proj.w_packed.clone()
    path = str(tmp_path / "best.bitorch")
    metrics = distill_1bit(
        model, torch.arange(600) % 7, steps=40, batch_size=4, seq_len=16, lr=5e-2,
        method="bayes", log_every=0, eval_every=10, save_best_path=path,
    )
    assert metrics["final_loss"] < metrics["initial_loss"]
    layer = model.layers[0].mlp.up_proj
    assert isinstance(layer, PackedBitLinear) and layer.mode == mode
    assert not torch.equal(layer.w_packed, before), "binary weights were never trained"

    ids = torch.arange(12)[None] % 7
    loaded = BitLlamaForCausalLM.from_bitorch(path).eval()
    with torch.no_grad():
        assert loaded(ids)[0].shape == (1, 12, 64)


def test_hf_config_parsing():
    base = {"hidden_size": 64, "num_attention_heads": 4}
    cfg = BitLlamaConfig.from_hf_dict({**base, "head_dim": None, "num_key_value_heads": None})
    assert cfg.resolved_head_dim() == 16 and cfg.num_key_value_heads == 4
    cfg = BitLlamaConfig.from_hf_dict({**base, "rope_parameters": {"rope_type": "default", "rope_theta": 5e5}})
    assert cfg.rope_theta == 5e5
    with pytest.raises(ValueError, match="RoPE scaling"):
        BitLlamaConfig.from_hf_dict({**base, "rope_scaling": {"rope_type": "llama3", "factor": 8.0}})


def test_generate_skips_the_unused_last_forward():
    model = BitLlamaForCausalLM(tiny_cfg())
    calls = []
    model.register_forward_pre_hook(lambda *a: calls.append(1))
    forward = model.forward
    model.forward = lambda *a, **k: (calls.append(1), forward(*a, **k))[1]
    out = model.generate(torch.tensor([[1, 5]]), max_new_tokens=4, temperature=0.0, eos_token_id=-1)
    assert out.shape == (1, 6) and len(calls) == 4


def test_packed_cache_with_inference_tensors_and_parametrization():
    x = torch.randn(3, 16)
    with torch.inference_mode():
        layer = bnn.BinaryLinear(16, 4).eval()
        assert torch.equal(layer(x), layer(x))

    class Negate(nn.Module):
        def forward(self, w):
            return -w

    layer = bnn.BinaryLinear(16, 4, bias=False).eval()
    with torch.no_grad():
        want = BF.binary_linear(x, -layer.weight)
        nn.utils.parametrize.register_parametrization(layer, "weight", Negate())
        assert torch.allclose(layer(x), want, atol=1e-5)


def test_distill_never_leaves_an_older_output_file(tmp_path):
    torch.manual_seed(0)
    model = BitLlamaForCausalLM(tiny_cfg(lora_rank=4))
    ids = torch.arange(12)[None] % 7
    with torch.no_grad():
        baseline = model.eval()(ids)[0]
    path = tmp_path / "out.bitorch"
    path.write_bytes(b"older unrelated file")
    data = torch.randint(0, 64, (2000,))
    metrics = distill_1bit(model, data, steps=4, seq_len=16, lr=50.0, log_every=0,
                           eval_every=2, save_best_path=str(path))
    assert metrics["final_loss"] > metrics["initial_loss"]  # diverged, so the baseline is the best
    with torch.no_grad():
        saved = BitLlamaForCausalLM.from_bitorch(str(path)).eval()(ids)[0]
    assert torch.allclose(saved, baseline, rtol=0.05, atol=0.05)


def test_distill_evaluates_the_last_step(tmp_path):
    torch.manual_seed(0)
    model = BitLlamaForCausalLM(tiny_cfg(lora_rank=4))
    path = str(tmp_path / "out.bitorch")
    distill_1bit(model, torch.arange(600) % 7, steps=20, seq_len=16, lr=1e-2, log_every=0,
                 eval_every=50, save_best_path=path)
    saved = BitLlamaForCausalLM.from_bitorch(path)
    assert saved.layers[0].mlp.up_proj.lora_B.abs().sum() > 0, "trained weights were discarded"


@pytest.fixture
def server_post():
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"<bos>": 0, "<eos>": 1, "hello": 2}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="<bos>"))
    model = BitLlamaForCausalLM(tiny_cfg(vocab_size=len(vocab), eos_token_id=1))
    model.tokenizer_json = tok.to_str()
    server = create_server(model, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(path, body):
        url = f"http://127.0.0.1:{server.server_address[1]}{path}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body)) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read())

    post.model = model
    yield post
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("body", [b"not json", b"[1]", b"\xff", b'{"max_tokens": "many"}',
                                  b'{"max_tokens": Infinity}', b'{"temperature": null}',
                                  b'{"messages": ["hi"]}'])
def test_server_rejects_malformed_requests(server_post, body):
    status, reply = server_post("/v1/chat/completions", body)
    assert status == 400 and "Invalid request" in reply["error"]


@pytest.mark.parametrize("path", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("last, reason", [(1, "stop"), (2, "length")])
def test_server_finish_reason(server_post, path, last, reason):
    server_post.model.generate = lambda ids, **kw: torch.cat([ids, torch.tensor([[2, last]])], dim=1)
    status, reply = server_post(path, b'{"prompt": "hello", "messages": [], "max_tokens": 2}')
    assert status == 200 and reply["choices"][0]["finish_reason"] == reason


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tied, vocab", [(True, 64), (False, 64), (True, 65536)])  # 65536: FP16 embeddings
def test_int8_head_matches_fp32_head(device, tied, vocab):
    torch.manual_seed(0)
    model = BitLlamaForCausalLM(tiny_cfg(vocab_size=vocab, tie_word_embeddings=tied), device=device).eval()
    ids = torch.randint(0, 64, (2, 5), device=device)
    with torch.no_grad():
        want = model(ids)[0]
        got = model(ids, int8_head=True)[0]
        assert got.shape == want.shape and (got - want).norm() < 0.01 * want.norm()

        # The INT8 copy follows in-place updates and is not part of the checkpoint.
        head = model.embed_tokens if tied else model.lm_head
        head.weight.mul_(-2.0)
        assert (model(ids, int8_head=True)[0] - model(ids)[0]).norm() < 0.01 * want.norm() * 2
    assert not any("int8" in k for k in model.state_dict())
    model.train()
    assert model._int8_head is None


def test_generate_can_use_the_fp32_head():
    model = BitLlamaForCausalLM(tiny_cfg()).eval()
    ids = torch.tensor([[1, 5]])
    model.generate(ids, max_new_tokens=2, int8_head=False)
    assert model._int8_head is None
    model.generate(ids, max_new_tokens=2)
    assert model._int8_head is not None
