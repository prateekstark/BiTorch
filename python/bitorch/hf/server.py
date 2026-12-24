"""Zero-dependency OpenAI-compatible HTTP server for .bitorch 1-bit models.

Exposes:
  GET  /health
  GET  /v1/models
  POST /v1/completions
  POST /v1/chat/completions
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any, Dict, List, Optional
import torch

from .llama import BitLlamaForCausalLM


def _load_tokenizer(model: BitLlamaForCausalLM):
    if not model.tokenizer_json:
        raise RuntimeError("Model does not contain an embedded tokenizer.json")
    from tokenizers import Tokenizer
    return Tokenizer.from_str(model.tokenizer_json)


def _format_chat_prompt(messages: List[Dict[str, str]]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def create_server(
    model: BitLlamaForCausalLM,
    model_name: str = "bitorch-1bit",
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Build an OpenAI-compatible ThreadingHTTPServer around a loaded BitLlamaForCausalLM."""
    tokenizer = _load_tokenizer(model)
    device = next(model.parameters()).device
    model.eval()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet default stderr logging

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_name, "device": str(device)})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "owned_by": "bitorch",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return

            try:
                req = self._read_json()
                if not isinstance(req, dict):
                    raise ValueError("Request body must be a JSON object")
                max_tokens = int(req.get("max_tokens", 128))
                temperature = float(req.get("temperature", 0.7))
                top_p = float(req.get("top_p", 0.9))

                if self.path == "/v1/chat/completions":
                    messages = req.get("messages", [])
                    prompt = _format_chat_prompt(messages)
                else:
                    prompt = str(req.get("prompt", ""))
            except (ValueError, TypeError, AttributeError, OverflowError) as exc:  # malformed JSON or field types
                self._send_json(400, {"error": f"Invalid request: {exc}"})
                return

            try:
                enc = tokenizer.encode(prompt)
                prompt_ids = enc.ids if enc.ids else [model.config.bos_token_id]
                inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

                t0 = time.perf_counter()
                out_ids = model.generate(
                    inp,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )[0].tolist()
                dt = time.perf_counter() - t0

                gen_ids = out_ids[len(prompt_ids) :]
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                tok_s = len(gen_ids) / max(dt, 1e-6)
                now = int(time.time())
                ended = bool(gen_ids) and gen_ids[-1] == model.config.eos_token_id
                finish_reason = "stop" if ended else "length"

                usage = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(gen_ids),
                    "total_tokens": len(out_ids),
                    "tokens_per_sec": round(tok_s, 2),
                }

                if self.path == "/v1/chat/completions":
                    resp = {
                        "id": f"chatcmpl-bitorch-{now}",
                        "object": "chat.completion",
                        "created": now,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": usage,
                    }
                else:
                    resp = {
                        "id": f"cmpl-bitorch-{now}",
                        "object": "text_completion",
                        "created": now,
                        "model": model_name,
                        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return ThreadingHTTPServer((host, port), Handler)


def serve_bitorch(
    path: str,
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "auto",
) -> None:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BitLlamaForCausalLM.from_bitorch(path, device=device)
    stats = model.memory_stats()
    print(
        f"Loaded {path} on {device} ({stats['total_mb']:.1f} MB, "
        f"{stats['compression_vs_fp16']:.1f}x smaller than FP16)"
    )
    server = create_server(model, model_name=path, host=host, port=port)
    print(f"Serving OpenAI-compatible API at http://{host}:{port}/v1/chat/completions")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
