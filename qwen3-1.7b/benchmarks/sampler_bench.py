"""Sampler cost per engine step (phase 4, sub-step 1).

What the engine pays for one sampler call on R rows of bf16 logits (Qwen3 vocab, 151,936):
the host builds the parameter buffers, the GPU runs the kernels, and the host waits for the
tokens (the engine syncs there every step anyway). Measured wall-clock per call with a sync,
200 calls per repetition, 5 repetitions after warmup, median of the repetition medians.

Compared with a textbook sort-based top-k/top-p (full sort of every row, cumulative sum, mask,
torch.multinomial), the way HF `generate` and older engines do it.

    uv run python benchmarks/sampler_bench.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qengine.sampling import Sampler, SamplingParams  # noqa: E402

V = 151936


def sort_based(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """Reference: sort, cut top-k, cumulative-sum cut for top-p, multinomial."""
    x = logits.float() / temperature
    sorted_x, idx = x.sort(dim=-1, descending=True)
    sorted_x[:, top_k:] = float("-inf")
    probs = sorted_x.softmax(dim=-1)
    before = probs.cumsum(dim=-1) - probs
    probs = probs.masked_fill(before >= top_p, 0.0)
    choice = torch.multinomial(probs, 1)
    return idx.gather(1, choice).squeeze(1)


def time_call(fn, calls=200, reps=5, warmup=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    medians = []
    for _ in range(reps):
        ts = []
        for _ in range(calls):
            t0 = time.perf_counter()
            fn().tolist()  # the engine reads the tokens on the host: same sync here
            ts.append(time.perf_counter() - t0)
        medians.append(statistics.median(ts))
    return statistics.median(medians) * 1e6  # µs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results/sampler_bench.json"))
    args = ap.parse_args()
    torch.manual_seed(0)
    sampler = Sampler(V, "cuda", max_rows=64)
    modes = {
        "greedy (argmax)": SamplingParams(),
        "T=1.0 (full: probs)": SamplingParams(temperature=1.0),
        "T=1.0 p=0.9 (full: fused)": SamplingParams(temperature=1.0, top_p=0.9),
        "T=1.0 min_p=0.05 (full: probs)": SamplingParams(temperature=1.0, min_p=0.05),
        "T=0.6 k=20 p=0.95 (top-k path)": SamplingParams(temperature=0.6, top_k=20, top_p=0.95),
        "T=0.7 k=20 p=0.8 (top-k path)": SamplingParams(temperature=0.7, top_k=20, top_p=0.8),
        "seeded T=1.0": SamplingParams(temperature=1.0, seed=1),
        "seeded T=1.0 p=0.9 (full sort)": SamplingParams(temperature=1.0, top_p=0.9, seed=1),
        "seeded T=0.6 k=20 p=0.95": SamplingParams(temperature=0.6, top_k=20, top_p=0.95, seed=1),
    }
    rows = []
    for R in (1, 16, 64):
        logits = (torch.randn(R, V, device="cuda") * 3).to(torch.bfloat16)
        for name, p in modes.items():
            us = time_call(lambda: sampler(logits, [p] * R, list(range(R))))
            rows.append({"rows": R, "mode": name, "us": round(us, 1)})
        us = time_call(lambda: sort_based(logits, 0.6, 20, 0.95))
        rows.append({"rows": R, "mode": "T=0.6 k=20 p=0.95 sort-based torch", "us": round(us, 1)})
    print(f"{'rows':>4}  {'mode':36s} {'µs/call':>8}")
    for r in rows:
        print(f"{r['rows']:>4}  {r['mode']:36s} {r['us']:>8.1f}")
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "results": rows}, indent=1))


if __name__ == "__main__":
    main()
