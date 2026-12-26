"""Shared timing helper for the BiTorch benchmarks."""

import os
import time
from typing import Callable, Dict

import torch

MIN_ROUNDS = 10
MIN_SAMPLE_S = 1e-3


def best_ms(fns: Dict[str, Callable[[], object]], device: str, warmup: int = 3) -> Dict[str, float]:
    """Best time per call in ms for each function.

    The functions take turns, so other load on the machine affects all of them alike,
    and the minimum drops the samples it slowed down. Calls shorter than 1 ms are
    repeated within a sample. Set BITORCH_BENCH_SECONDS to change how long each
    comparison samples (default 3).
    """
    seconds = float(os.environ.get("BITORCH_BENCH_SECONDS", "3"))
    is_cuda = str(device).startswith("cuda")

    def sample(fn, calls: int) -> float:
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(calls):
            fn()
        if is_cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / calls

    calls = {}
    for name, fn in fns.items():
        once = min(sample(fn, 1) for _ in range(max(warmup, 1)))
        calls[name] = max(1, int(MIN_SAMPLE_S / once + 0.5))

    best = {name: float("inf") for name in fns}
    deadline = time.perf_counter() + seconds
    rounds = 0
    while rounds < MIN_ROUNDS or time.perf_counter() < deadline:
        for name, fn in fns.items():
            best[name] = min(best[name], sample(fn, calls[name]))
        rounds += 1
    return {name: t * 1000.0 for name, t in best.items()}
