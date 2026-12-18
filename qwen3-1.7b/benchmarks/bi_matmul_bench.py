"""Choose the ONE tile configuration of the batch-invariant matmul (phase 3, sub-step 6).

    uv run python benchmarks/bi_matmul_bench.py

For each candidate: time of the model's five GEMM shapes at M = 1, 16, 64 (decode) and 2048
(prefill), median of 7 x 20 calls, against cuBLAS (F.linear). Each call reads a different copy
of the weight (copies rotate through >= 256 MiB), so the weights come from DRAM as in a real
forward pass and not from the L2 cache (a first version read one copy 20 times and "beat" the
bandwidth roofline at M=1). A decode step at M rows runs the
first four shapes once per layer (28 layers) plus lm_head once; the score is the per-token
decode-step GEMM time at M = 1 and 64 plus the 2048-token prefill, relative to cuBLAS.
Writes benchmarks/results/bi_matmul.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qengine.kernels.bi_matmul import bi_matmul  # noqa: E402

cfg = json.loads((ROOT / "models/Qwen3-1.7B/config.json").read_text())
H, I, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
q = cfg["num_attention_heads"] * cfg["head_dim"]
kv = cfg["num_key_value_heads"] * cfg["head_dim"]
L = cfg["num_hidden_layers"]
SHAPES = {"qkv": (q + 2 * kv, H), "o": (H, q), "gate_up": (2 * I, H), "down": (H, I), "lm_head": (V, H)}
CANDIDATES = [  # BLOCK_M, BLOCK_N, BLOCK_K, warps, stages
    (16, 32, 128, 4, 4), (16, 64, 128, 4, 4), (16, 64, 64, 4, 4), (16, 128, 64, 4, 4),
    (32, 64, 64, 4, 4), (32, 64, 128, 4, 3), (32, 128, 64, 4, 4),
    (64, 64, 64, 4, 3), (64, 128, 64, 4, 3), (64, 128, 64, 8, 3), (128, 128, 64, 8, 3),
]
MS = (1, 16, 64, 2048)


def timed(f, ws, reps=7, n=20):
    for i in range(3):
        f(ws[i % len(ws)])
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for i in range(n):
            f(ws[i % len(ws)])
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / n * 1e3)  # us
    return statistics.median(out)


def model_time(times):
    """us of all GEMMs of one forward at each M: per-layer shapes x L + lm_head."""
    return {M: sum(times[s][M] * (1 if s == "lm_head" else L) for s in SHAPES) for M in MS}


def main():
    torch.manual_seed(0)
    W = {}
    for s, (n, k) in SHAPES.items():
        copies = max(2, -(-(256 << 20) // (n * k * 2)))
        W[s] = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(copies)]
    X = {s: torch.randn(max(MS), k, device="cuda", dtype=torch.bfloat16) for s, (n, k) in SHAPES.items()}
    cublas = {s: {M: timed(lambda w: F.linear(X[s][:M], w), W[s]) for M in MS} for s in SHAPES}
    base = model_time(cublas)
    print("cuBLAS, all GEMMs of one forward: " + "  ".join(f"M={M}: {base[M]/1e3:.2f} ms" for M in MS), flush=True)
    rows = []
    for c in CANDIDATES:
        try:
            t = {s: {M: timed(lambda w: bi_matmul(X[s][:M], w, config=c), W[s]) for M in MS} for s in SHAPES}
        except Exception as e:  # e.g. out of shared memory
            print(f"{c}: {type(e).__name__}")
            continue
        mt = model_time(t)
        rel = {M: mt[M] / base[M] for M in MS}
        score = (rel[1] + rel[64] + rel[2048]) / 3
        rows.append({"config": c, "ms": {M: mt[M] / 1e3 for M in MS}, "vs_cublas": rel, "score": score})
        print(f"{c}: " + "  ".join(f"M={M}: {mt[M]/1e3:6.2f} ms ({rel[M]:.2f}x)" for M in MS) + f"  score {score:.3f}", flush=True)
    best = min(rows, key=lambda r: r["score"])
    print(f"best: {best['config']}")
    (ROOT / "benchmarks/results/bi_matmul.json").write_text(json.dumps(
        {"cublas_ms": {M: base[M] / 1e3 for M in MS}, "rows": rows, "best": best["config"]}, indent=1))


if __name__ == "__main__":
    main()
