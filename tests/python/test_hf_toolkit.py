"""Tests for bitorch.hf: PackedBitLinear, BitLlamaForCausalLM, convert, distill, and server."""

import json
import os
import threading
import urllib.request
import pytest
import torch
import torch.nn as nn

import bitorch.hf as bhf
from bitorch.hf import (
    PackedBitLinear,
    BitLlamaConfig,
    BitLlamaForCausalLM,
    quantize_model_1bit,
    distill_1bit,
    create_server,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["w1a8", "w1a32", "w1a1"])
def test_packed_bit_linear_and_lora_upgrade(device, mode):
    torch.manual_seed(0)
    lin = nn.Linear(64, 48, bias=True).to(device)
    packed = PackedBitLinear.from_linear(lin, mode=mode)
    assert len(list(packed.parameters())) == 0
    assert packed.memory_bytes() < lin.weight.numel() * 4

    x = torch.randn(4, 64, device=device)
    y_packed = packed(x)
    assert y_packed.shape == (4, 48)
    assert torch.isfinite(y_packed).all()

    # Upgrading to BinaryLoRA preserves exact initial output (lora_B = 0)
    lora = packed.to_binary_lora(rank=4)
    y_lora = lora(x)
    assert torch.allclose(y_packed, y_lora, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_bitllama_kv_cache_and_bitorch_roundtrip(tmp_path, device):
    torch.manual_seed(42)
    cfg = BitLlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        quant_mode="w1a32",
        lora_rank=4,
    )
    model = BitLlamaForCausalLM(cfg, device=device)
    model.eval()

    ids = torch.randint(0, 128, (1, 10), device=device)
    with torch.no_grad():
        logits_full, _ = model(ids)
        logits_prefill, caches = model(ids[:, :6])
        logits_step, caches = model(ids[:, 6:], kv_caches=caches)
    assert torch.allclose(logits_full[:, 6:, :], logits_step, atol=1e-4)

    # Save portable .bitorch and reload onto target device
    ckpt = str(tmp_path / "tiny.bitorch")
    model.save_bitorch(ckpt)
    assert os.path.exists(ckpt)

    reloaded = BitLlamaForCausalLM.from_bitorch(ckpt, device=device)
    reloaded.eval()
    with torch.no_grad():
        logits_re, _ = reloaded(ids)
    assert torch.allclose(logits_full, logits_re, atol=5e-2, rtol=1e-2)

    gen = reloaded.generate(ids[:, :4], max_new_tokens=5, temperature=0.0)
    assert gen.shape == (1, 9)


@pytest.mark.parametrize("method", ["packed", "lora", "bayes"])
def test_quantize_model_1bit_universal(method):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 16))
    quantize_model_1bit(m, mode="w1a8", method=method, rank=4, skip=())
    x = torch.randn(4, 64)
    y = m(x)
    assert y.shape == (4, 16)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("method", ["lora", "lozo"])
def test_distill_1bit_reduces_loss(method):
    torch.manual_seed(0)
    cfg = BitLlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        quant_mode="w1a8",
        lora_rank=4,
    )
    student = BitLlamaForCausalLM(cfg, device="cpu")
    # Repetitive sequence so loss drops reliably in a few steps
    pattern = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8] * 32, dtype=torch.long)
    metrics = distill_1bit(
        student,
        pattern,
        steps=25,
        batch_size=2,
        seq_len=16,
        lr=1e-2 if method == "lora" else 5e-3,
        method=method,
        log_every=0,
    )
    assert metrics["final_loss"] < metrics["initial_loss"]


def test_openai_server_endpoints():
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<bos>": 0, "<eos>": 1, "hello": 2, "world": 3, " ": 4, "user": 5, "assistant": 6}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<bos>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()

    cfg = BitLlamaConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        quant_mode="w1a8",
        bos_token_id=0,
        eos_token_id=1,
    )
    model = BitLlamaForCausalLM(cfg, device="cpu")
    model.tokenizer_json = tok.to_str()

    server = create_server(model, model_name="test-1bit", host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode())
            assert health["status"] == "ok"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
            models_resp = json.loads(r.read().decode())
            assert models_resp["data"][0]["id"] == "test-1bit"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "test-1bit",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 4,
                "temperature": 0.0,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            chat = json.loads(r.read().decode())
            assert chat["object"] == "chat.completion"
            assert "content" in chat["choices"][0]["message"]
            assert chat["usage"]["completion_tokens"] > 0
    finally:
        server.shutdown()
        server.server_close()
