"""Page (block) size for the paged KV cache: FlashInfer decode + prefill time and plan() cost
(phase 3, sub-step 1). Writes benchmarks/results/page_size.json.

    uv run python benchmarks/page_size_bench.py

Blocks are taken from a shuffled pool (a fragmented cache, the realistic case). GPU time: CUDA
events around 50 run() calls after 10 warmups, median of 7 repetitions. plan(): host time,
median of 50 calls.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qengine.config import Qwen3Config  # noqa: E402
from qengine.model.layers.attention import _fi  # noqa: E402

CFG = Qwen3Config.from_model_dir(ROOT / "models/Qwen3-1.7B")
H, HK, D = CFG.num_attention_heads, CFG.num_key_value_heads, CFG.head_dim
CASES = [("decode", 1, 1000, 1), ("decode", 16, 1000, 1), ("decode", 64, 500, 1),
         ("prefill", 1, 1024, 512), ("prefill", 8, 1024, 128)]  # (mode, batch, ctx, new tokens)
PAGE_SIZES = [1, 16, 32, 64]


def gpu_time_us(fn, inner=50, reps=7):
    for _ in range(10):
        fn()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(inner):
            fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) * 1e3 / inner)
    return statistics.median(out)


def run_case(mode, batch, ctx, new, page):
    fi = _fi()
    pages_per_seq = -(-ctx // page)
    n_pages = batch * pages_per_seq + 1
    k = torch.randn(n_pages, page, HK, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    ids = list(range(1, n_pages))
    random.Random(0).shuffle(ids)
    indices = torch.tensor(ids[:batch * pages_per_seq], dtype=torch.int32)
    indptr = torch.arange(0, batch + 1, dtype=torch.int32) * pages_per_seq
    last = torch.full((batch,), ctx - (pages_per_seq - 1) * page, dtype=torch.int32)
    ws = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    q = torch.randn(batch * new, H, D, device="cuda", dtype=torch.bfloat16)
    if mode == "decode":
        w = fi.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
        plan = lambda: w.plan(indptr, indices, last, H, HK, D, page,  # noqa: E731
                              q_data_type=torch.bfloat16, sm_scale=D ** -0.5)
    else:
        w = fi.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
        qo = torch.arange(0, batch + 1, dtype=torch.int32) * new
        plan = lambda: w.plan(qo, indptr, indices, last, H, HK, D, page, causal=True,  # noqa: E731
                              q_data_type=torch.bfloat16, sm_scale=D ** -0.5)
    plan()
    torch.cuda.synchronize()
    plan_t = []
    for _ in range(50):
        t0 = time.perf_counter()
        plan()
        plan_t.append((time.perf_counter() - t0) * 1e6)
    torch.cuda.synchronize()
    gpu = gpu_time_us(lambda: w.run(q, (k, v)))
    kv_bytes = batch * ctx * HK * D * 2 * 2  # K and V actually read
    return {"mode": mode, "batch": batch, "ctx": ctx, "new_tokens": new, "page_size": page,
            "gpu_us": gpu, "plan_us": statistics.median(plan_t), "kv_gbs": kv_bytes / gpu / 1e3}


def main():
    rows = []
    for mode, b, ctx, new in CASES:
        for p in PAGE_SIZES:
            r = run_case(mode, b, ctx, new, p)
            rows.append(r)
            print(f"{mode:7} bs={b:<3} ctx={ctx:<5} new={new:<4} page={p:<3} "
                  f"gpu {r['gpu_us']:8.1f} us  ({r['kv_gbs']:5.0f} GB/s KV)  plan {r['plan_us']:7.1f} us", flush=True)
    out = ROOT / "benchmarks/results/page_size.json"
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "rows": rows}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
