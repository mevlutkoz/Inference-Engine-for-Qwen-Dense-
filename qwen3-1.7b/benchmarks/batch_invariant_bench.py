"""Cost of the batch-invariant mode where it should show: long contexts (no split-KV in our
attention kernel) and prefill (our GEMM and attention kernels vs cuBLAS and FlashInfer).
Phase 3, sub-step 6. One mode per process (two models do not fit next to each other):

    uv run python benchmarks/batch_invariant_bench.py --mode default
    uv run python benchmarks/batch_invariant_bench.py --mode invariant

Decode: B requests with a context of C tokens, graph-replayed decode steps, median of 5 x 20
steps. Prefill: one 2048-token prompt in one step (eager), median of 5.
Writes benchmarks/results/batch_invariant_<mode>.json.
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
from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks  # noqa: E402
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.model_runner import ModelRunner, StepRequest  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402

DECODE = [(1, 1024), (1, 8192), (4, 4096), (16, 1024)]  # (B, context); B=64: batch_decode_bench.py
STEPS = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["default", "invariant"], required=True)
    args = ap.parse_args()
    model, _ = build_model(ROOT / "models/Qwen3-1.7B", "cuda", torch.bfloat16,
                           engine=EngineConfig(batch_invariant=args.mode == "invariant"))
    cache = PagedKVCache(model.cfg, 1 + 1200, "cuda", torch.bfloat16)  # 19200 positions, 2.05 GiB
    runner = ModelRunner(model, cache, max_batched_tokens=2048)
    pool = cache.pool
    res = {"decode": {}, "prefill_2048_ms": None}

    def prefill(seq, n, start=0):  # chunks of 2048 tokens
        for s in range(start, n, 2048):
            e = min(n, s + 2048)
            runner.forward([StepRequest(seq, [1000 + (i % 5000) for i in range(s, e)], s)])

    for B, C in DECODE:
        seqs = [SequenceBlocks() for _ in range(B)]
        for s in seqs:
            s.grow(pool, C + 5 * STEPS + 30)
            prefill(s, C)
        pos = C

        def run_steps():
            nonlocal pos
            for _ in range(STEPS):
                runner.forward([StepRequest(s, [7], pos) for s in seqs])
                pos += 1

        run_steps()  # warmup (+ capture)
        times = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            run_steps()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) / STEPS * 1e3)
        for s in seqs:
            s.free(pool)
        res["decode"][f"B={B} ctx={C}"] = statistics.median(times)
        print(f"decode B={B:<3d} context {C:5d}: step {statistics.median(times):6.2f} ms", flush=True)
    seq = SequenceBlocks()
    seq.grow(pool, 2048)
    prefill(seq, 2048)
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        prefill(seq, 2048)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
    seq.free(pool)
    res["prefill_2048_ms"] = statistics.median(times)
    print(f"prefill 2048 tokens: {res['prefill_2048_ms']:.1f} ms", flush=True)
    res["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    out = ROOT / f"benchmarks/results/batch_invariant_{args.mode}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"peak {res['peak_gib']:.2f} GiB; wrote {out}")


if __name__ == "__main__":
    main()
