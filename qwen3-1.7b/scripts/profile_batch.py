"""Nsight Systems profile of a batch-64 decode step (phase 3, sub-step 7).

    uv run python scripts/profile_batch.py record     # writes profiles/batch64.nsys-rep (git-ignored)
    uv run python scripts/profile_batch.py kernels    # per-op table of one step

64 requests with ~200 tokens of context each, decode steps replayed from the B=64 CUDA graph,
each step in an NVTX range "step". The table: GPU time per op per step (median over steps),
the bytes the op must read from DRAM (weights; for attention the K/V of all 64 contexts), the
resulting GB/s and % of the measured roofline.

Kernel names: our Triton kernels and FlashInfer's are named; cuBLAS GEMM kernels are not, so a
GEMM is labelled by the op that ran just before it, in the layer's fixed order:
    add_rmsnorm -> qkv -> qk_norm_rope -> attention -> o -> add_rmsnorm -> gate_up -> silu -> down
"""

from __future__ import annotations

import json
import os
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "profiles"
B, CTX, WARM, STEPS = 64, 200, 10, 100


def run() -> None:
    import torch
    import torch.cuda.nvtx as nvtx

    sys.path.insert(0, str(ROOT))
    from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks
    from qengine.config import EngineConfig
    from qengine.engine.model_runner import ModelRunner, StepRequest
    from qengine.model.qwen3 import build_model

    model, _ = build_model(ROOT / "models/Qwen3-1.7B", "cuda", torch.bfloat16, engine=EngineConfig())
    per_seq = -(-(CTX + WARM + STEPS + 2) // 16)
    cache = PagedKVCache(model.cfg, 1 + B * per_seq, "cuda", torch.bfloat16)
    runner = ModelRunner(model, cache)
    seqs = []
    for i in range(B):
        s = SequenceBlocks()
        s.grow(cache.pool, CTX + WARM + STEPS + 1)
        runner.forward([StepRequest(s, [1000 + (i * 7 + j) % 5000 for j in range(CTX)], 0)])
        seqs.append(s)
    pos = CTX
    for k in range(WARM + STEPS):
        if k == WARM:
            torch.cuda.synchronize()
        if k >= WARM:
            nvtx.range_push("step")
        runner.forward([StepRequest(s, [7], pos) for s in seqs]).argmax(-1).tolist()
        if k >= WARM:
            nvtx.range_pop()
        pos += 1


def record() -> None:
    OUT.mkdir(exist_ok=True)
    cmd = ["nsys", "profile", "-t", "cuda,nvtx", "--cuda-graph-trace=node", "--force-overwrite", "true",
           "-o", str(OUT / "batch64"), sys.executable, __file__, "run"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def _op(name: str) -> str | None:
    table = [("_add_rmsnorm", "add_rmsnorm"), ("_qk_norm_rope", "qk_norm_rope"), ("_silu_mul", "silu_mul"),
             ("BatchDecode", "attention"), ("MergeStates", "attention (merge)"), ("indexSelect", "rope cos/sin gather"),
             ("ArgMax", "argmax"), ("store_kv", "kv write"), ("_kv", "kv write"), ("embedding", "embedding"),
             ("index_select", "rope cos/sin gather")]
    for key, op in table:
        if key in name:
            return op
    return None


def kernels() -> None:
    rep, db = OUT / "batch64.nsys-rep", OUT / "batch64.sqlite"
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(db), str(rep)],
                   check=True, stdout=subprocess.DEVNULL)
    cfg = json.loads((ROOT / "models/Qwen3-1.7B/config.json").read_text())
    roofline = json.loads((ROOT / "benchmarks/results/bandwidth_balanced.json").read_text())["roofline_read_gbs"]
    h, inter, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    hq, hkv, d, L = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"]
    w = {"qkv_proj": (hq + 2 * hkv) * d * h * 2, "o_proj": h * hq * d * 2, "gate_up_proj": 2 * inter * h * 2,
         "down_proj": h * inter * 2, "lm_head": vocab * h * 2}
    ctx_mid = CTX + STEPS / 2  # average context during the measured steps
    kv_bytes_layer = B * ctx_mid * hkv * d * 2 * 2  # K and V of 64 contexts, one layer
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    steps = sorted((s, e) for s, e, t, tid in con.execute(
        "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL") if (t or names.get(tid)) == "step")
    per_step, counts, unknown, walls = [], {}, {}, []
    after = {"add_rmsnorm": None, "qk_norm_rope": None, "attention": "o_proj", "attention (merge)": "o_proj",
             "silu_mul": "down_proj"}
    for s, e in steps:
        walls.append((e - s) / 1e3)
        rows = con.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL "
                           "WHERE start >= ? AND start < ? ORDER BY start", (s, e)).fetchall()
        times, n, prev, norms = {}, {}, None, 0
        gemm_idx = [i for i, r in enumerate(rows) if _op(names[r[2]]) is None]
        for i, (a, b, sid) in enumerate(rows):
            op = _op(names[sid])
            if op == "add_rmsnorm":
                norms += 1
            if op is None:  # a GEMM
                unknown[names[sid][:90]] = unknown.get(names[sid][:90], 0) + 1
                if i == gemm_idx[-1]:
                    op = "lm_head"
                elif prev == "add_rmsnorm":
                    op = "qkv_proj" if norms % 2 == 1 else "gate_up_proj"
                else:
                    op = after.get(prev) or f"gemm after {prev}"
            else:
                prev = op
            times[op] = times.get(op, 0) + (b - a) / 1e3
            n[op] = n.get(op, 0) + 1
        per_step.append(times)
        counts = n
    con.close()
    total = statistics.median(sum(t.values()) for t in per_step)
    ops = sorted(per_step[0], key=lambda o: -statistics.median(t.get(o, 0) for t in per_step))
    print(f"B={B} decode step (graph), context {CTX}..{CTX + STEPS}, median over {len(per_step)} steps; "
          f"wall {statistics.median(walls):.0f} µs, GPU busy {total:.0f} µs; roofline {roofline:.1f} GB/s\n")
    print("| op | kernels/step | time/step (µs) | share | bytes read/step | GB/s | % roofline |")
    print("|---|---|---|---|---|---|---|")
    sum_t = sum_b = 0.0
    for op in ops:
        t = statistics.median(x.get(op, 0) for x in per_step)
        nbytes = w[op] * counts[op] if op in w else (kv_bytes_layer * L if op == "attention" else None)
        if nbytes:
            sum_t += t
            sum_b += nbytes
            bw = nbytes / (t * 1e-6) / 1e9
            print(f"| {op} | {counts[op]} | {t:.1f} | {100 * t / total:.1f}% | {nbytes / 1e6:.1f} MB | {bw:.0f} | {100 * bw / roofline:.1f}% |")
        else:
            print(f"| {op} | {counts[op]} | {t:.1f} | {100 * t / total:.1f}% | | | |")
    bw = sum_b / (sum_t * 1e-6) / 1e9
    print(f"| **GEMMs + attention** | | {sum_t:.1f} | {100 * sum_t / total:.1f}% | {sum_b / 1e9:.3f} GB | {bw:.0f} | {100 * bw / roofline:.1f}% |")
    print(f"| **total GPU busy** | {sum(counts.values())} | {total:.1f} | 100% | | | |")
    print("\nGEMM kernels seen (name: count over all steps):")
    for k, v in sorted(unknown.items(), key=lambda x: -x[1]):
        print(f"  {v:6d}  {k}")


if __name__ == "__main__":
    os.chdir(ROOT)
    {"run": run, "record": record, "kernels": kernels}[sys.argv[1]]()
