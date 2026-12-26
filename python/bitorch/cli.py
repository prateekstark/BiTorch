"""BiTorch CLI: convert, distill, inspect, generate, and serve 1-bit HF models.

Commands:
  bitorch convert  <repo_or_dir> -o model.bitorch [--mode w1a8] [--lora-rank 0]
  bitorch distill  <repo_or_dir> --data <file.txt|file.bin> -o model.bitorch
  bitorch generate <model.bitorch> --prompt "..." [--max-tokens 128]
  bitorch serve    <model.bitorch> [--host 127.0.0.1] [--port 8000]
  bitorch info     <model.bitorch>
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np
import torch

from . import backend_info
from .hf.llama import BitLlamaForCausalLM
from .hf.convert import distill_1bit
from .hf.server import serve_bitorch


def _pick_device(dev: str) -> str:
    if dev == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return dev


def _cmd_convert(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    print(f"Loading & stream-packing '{args.model}' (mode={args.mode}, svid={args.svid}, lora_rank={args.lora_rank})...")
    model = BitLlamaForCausalLM.from_pretrained(
        args.model,
        mode=args.mode,
        lora_rank=args.lora_rank,
        device="cpu",
        revision=args.revision,
        svid=args.svid,
    )
    model.save_bitorch(args.output)
    dt = time.perf_counter() - t0
    stats = model.memory_stats()
    file_mb = os.path.getsize(args.output) / (1024 ** 2)
    print(
        f"Saved {args.output} ({file_mb:.2f} MB on disk) in {dt:.1f}s\n"
        f"  Params:       {stats['total_params'] / 1e6:.2f}M\n"
        f"  1-bit linear: {stats['packed_linear_mb']:.2f} MB | Embed/Norm: {stats['fp_embed_norm_mb']:.2f} MB\n"
        f"  Compression:  {stats['compression_vs_fp16']:.2f}x vs FP16 ({stats['fp16_baseline_mb']:.1f} MB) | "
        f"{stats['compression_vs_fp32']:.2f}x vs FP32 ({stats['fp32_baseline_mb']:.1f} MB)"
    )


def _cmd_distill(args: argparse.Namespace) -> None:
    device = _pick_device(args.device)
    lora_rank = args.lora_rank if args.method in ("lora", "lozo") else 0
    if args.model.endswith(".bitorch"):
        model = BitLlamaForCausalLM.from_bitorch(args.model, device=device)
    else:
        model = BitLlamaForCausalLM.from_pretrained(
            args.model,
            mode=args.mode,
            lora_rank=lora_rank,
            device=device,
        )

    if args.data.endswith(".bin"):
        raw = np.memmap(args.data, dtype=np.uint16, mode="r")
        limit = min(len(raw), args.max_data_tokens)
        token_ids = torch.from_numpy(np.array(raw[:limit], dtype=np.int64))
    else:
        if not model.tokenizer_json:
            raise RuntimeError("Model has no embedded tokenizer.json to tokenize text data.")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_str(model.tokenizer_json)
        with open(args.data, "r", encoding="utf-8") as f:
            text = f.read(args.max_data_chars)
        token_ids = torch.tensor(tok.encode(text).ids, dtype=torch.long)

    # Hold out last 10% for validation when eval_every > 0
    val_ids = None
    train_ids = token_ids
    if args.eval_every > 0 and token_ids.numel() > args.seq_len * 20:
        split = int(token_ids.numel() * 0.9)
        train_ids = token_ids[:split]
        val_ids = token_ids[split:]

    steps_lbl = "indefinite" if args.steps <= 0 else str(args.steps)
    print(
        f"Distilling on {device} | method={args.method} | train_tokens={train_ids.numel():,} "
        f"| steps={steps_lbl} | B={args.batch_size}, T={args.seq_len}",
        flush=True,
    )
    metrics = distill_1bit(
        model,
        train_ids,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        method=args.method,
        log_every=args.log_every,
        eval_every=args.eval_every,
        val_token_ids=val_ids,
        save_best_path=args.output if args.eval_every > 0 else None,
        sample_prompt=args.sample_prompt,
        sample_tokens=args.sample_tokens,
    )
    if args.eval_every <= 0 or not os.path.exists(args.output):
        model.save_bitorch(args.output)
    file_mb = os.path.getsize(args.output) / (1024 ** 2)
    print(
        f"Best/final checkpoint at {args.output} ({file_mb:.2f} MB) | "
        f"loss: {metrics['initial_loss']:.4f} -> {metrics['final_loss']:.4f} | "
        f"{metrics['tokens_per_sec']:.0f} tok/s",
        flush=True,
    )


def _cmd_generate(args: argparse.Namespace) -> None:
    device = _pick_device(args.device)
    model = BitLlamaForCausalLM.from_bitorch(args.model, device=device)
    if not model.tokenizer_json:
        raise RuntimeError("Model file does not contain an embedded tokenizer.json")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(model.tokenizer_json)

    prompt = args.prompt
    if args.chat:
        prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    ids = tok.encode(prompt).ids or [model.config.bos_token_id]
    inp = torch.tensor([ids], dtype=torch.long, device=device)

    t0 = time.perf_counter()
    out = model.generate(
        inp,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )[0].tolist()
    dt = time.perf_counter() - t0
    gen_ids = out[len(ids) :]
    text = tok.decode(gen_ids, skip_special_tokens=True)
    print(text)
    print(f"\n[{len(gen_ids)} tokens in {dt:.2f}s — {len(gen_ids) / max(dt, 1e-6):.1f} tok/s on {device}]", file=sys.stderr)


def _cmd_serve(args: argparse.Namespace) -> None:
    serve_bitorch(args.model, host=args.host, port=args.port, device=args.device)


def _cmd_info(args: argparse.Namespace) -> None:
    info = backend_info()
    print(
        f"BiTorch {info['version']} | AVX2={info['has_avx2']} POPCNT={info['has_popcnt']} "
        f"OpenMP={info['has_openmp']} ({info['cpu_threads']}T) CUDA={info['has_cuda']}"
    )
    if args.model:
        model = BitLlamaForCausalLM.from_bitorch(args.model, device="cpu")
        stats = model.memory_stats()
        cfg = model.config
        file_mb = os.path.getsize(args.model) / (1024 ** 2)
        print(f"File:         {args.model} ({file_mb:.2f} MB)")
        print(
            f"Arch:         {cfg.model_type} | L={cfg.num_hidden_layers} H={cfg.num_attention_heads} "
            f"(KV={cfg.num_key_value_heads}) D={cfg.hidden_size} FFN={cfg.intermediate_size} V={cfg.vocab_size}"
        )
        print(
            f"Quant:        mode={cfg.quant_mode} | svid={cfg.svid} | "
            f"lora_rank={cfg.lora_rank} | tied_embed={cfg.tie_word_embeddings}"
        )
        print(
            f"Memory:       {stats['total_mb']:.2f} MB total ({stats['packed_linear_mb']:.2f} MB 1-bit linear, "
            f"{stats['compression_vs_fp16']:.2f}x vs FP16)"
        )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="bitorch", description="BiTorch 1-bit LLM Toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_conv = sub.add_parser("convert", help="Convert a Hugging Face model to 1-bit .bitorch")
    p_conv.add_argument("model", help="HF repo id (e.g. HuggingFaceTB/SmolLM2-135M-Instruct) or local dir")
    p_conv.add_argument("-o", "--output", required=True, help="Output .bitorch path")
    p_conv.add_argument(
        "--mode", default="w1a8", choices=["w1a8", "w158a8", "w1x2a8", "w1a32", "w1a1"]
    )
    p_conv.add_argument(
        "--svid", action="store_true", help="Use OneBit/ARB-LLM SVID row-column decomposition for 1-bit modes"
    )
    p_conv.add_argument("--lora-rank", type=int, default=0, help="Attach BinaryLoRA adapters (0 = pure packed)")
    p_conv.add_argument("--revision", default=None)
    p_conv.set_defaults(func=_cmd_convert)

    p_dist = sub.add_parser("distill", help="Recover 1-bit accuracy via LoRA, BayesBiNN2, or zero-autograd BiLOZO")
    p_dist.add_argument("model", help="HF repo id, local dir, or .bitorch file")
    p_dist.add_argument("--data", required=True, help="Calibration text (.txt) or uint16 token file (.bin)")
    p_dist.add_argument("-o", "--output", required=True, help="Output .bitorch path")
    p_dist.add_argument("--mode", default="w1a8", choices=["w1a8", "w1a32", "w1a1"])
    p_dist.add_argument("--method", default="lora", choices=["lora", "bayes", "lozo"])
    p_dist.add_argument("--lora-rank", type=int, default=8)
    p_dist.add_argument("--steps", type=int, default=200, help="Steps (0 = run indefinitely until stopped)")
    p_dist.add_argument("--batch-size", type=int, default=4)
    p_dist.add_argument("--seq-len", type=int, default=128)
    p_dist.add_argument("--lr", type=float, default=1e-3)
    p_dist.add_argument("--log-every", type=int, default=50)
    p_dist.add_argument("--eval-every", type=int, default=0, help="Eval val loss, save best ckpt & sample every N steps")
    p_dist.add_argument("--sample-prompt", default=None, help="Prompt for periodic sample generation")
    p_dist.add_argument("--sample-tokens", type=int, default=48)
    p_dist.add_argument("--max-data-tokens", type=int, default=200000)
    p_dist.add_argument("--max-data-chars", type=int, default=500000)
    p_dist.add_argument("--device", default="auto")
    p_dist.set_defaults(func=_cmd_distill)

    p_gen = sub.add_parser("generate", help="Generate text from a .bitorch model")
    p_gen.add_argument("model", help="Path to .bitorch file")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--chat", action="store_true", help="Wrap prompt in ChatML format")
    p_gen.add_argument("--max-tokens", type=int, default=128)
    p_gen.add_argument("--temperature", type=float, default=0.7)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--device", default="auto")
    p_gen.set_defaults(func=_cmd_generate)

    p_srv = sub.add_parser("serve", help="Serve a .bitorch model with an OpenAI-compatible HTTP API")
    p_srv.add_argument("model", help="Path to .bitorch file")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--device", default="auto")
    p_srv.set_defaults(func=_cmd_serve)

    p_info = sub.add_parser("info", help="Show backend capabilities and inspect a .bitorch file")
    p_info.add_argument("model", nargs="?", default=None)
    p_info.set_defaults(func=_cmd_info)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
