"""Nsight Systems profile of decode steps: eager vs CUDA graph (phase 2, sub-step 6).

Two steps in one command:

    # 1. record (one run per mode; writes profiles/decode_<mode>.nsys-rep, git-ignored)
    uv run python scripts/profile_decode.py record
    # 2. analyse the recordings (exports SQLite and prints the per-step table)
    uv run python scripts/profile_decode.py analyse
    # 3. the same steps WITHOUT the profiler: host-side wall and enqueue times
    uv run python scripts/profile_decode.py timing
    # 4. per-kernel breakdown of one graph decode step (needs 1 + 2; sub-step 7)
    uv run python scripts/profile_decode.py kernels

Open the .nsys-rep files in the Nsight Systems GUI to see the timelines themselves.

Each decode step is wrapped in NVTX ranges (labels that appear on the nsys timeline):
    "step"     the whole step, host side: from the first launch to the token on the host
    "enqueue"  the part where the CPU launches the step's work (kernels or one graph replay)
    "sync"     the CPU waiting for the GPU to finish (int(token))
Per step we report: wall time, CPU enqueue time, GPU busy time (sum of kernel durations in the
step's window; one stream, so kernels do not overlap), GPU idle = wall - busy, kernel count.
"""

from __future__ import annotations

import os
import sqlite3
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "profiles"
# Phase 6: PROFILE_MODEL=Qwen3-4B-Instruct-2507-FP8 profiles another model folder (graph mode
# only makes sense for the kernel table); its recordings get the model name as a suffix.
MODEL = os.environ.get("PROFILE_MODEL", "Qwen3-1.7B")
SUFFIX = "" if MODEL == "Qwen3-1.7B" else f"_{MODEL}"
PROMPT = "Explain what a KV cache is in two sentences."
WARM, STEPS = 30, 100


def run_mode(mode: str, timing: bool = False) -> None:
    """Executed under nsys: prefill, warm up, then STEPS decode steps with NVTX ranges.
    timing=True: no profiler; host clocks per step instead (the profiler itself slows every
    CUDA API call down, which inflates the eager mode's launch cost)."""
    import time

    import torch
    import torch.cuda.nvtx as nvtx

    sys.path.insert(0, str(ROOT))
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.engine.cuda_graph import decode_graph
    from qengine.model.qwen3 import build_model
    from qengine.tokenizer import Qwen3Tokenizer

    tok = Qwen3Tokenizer(ROOT / "models" / MODEL)
    model, _ = build_model(ROOT / "models" / MODEL, "cuda", torch.bfloat16,
                           engine=EngineConfig(cuda_graph=(mode == "graph")))
    cache = KVCache(model.cfg, 4096, "cuda", torch.bfloat16)
    model.model.rotary_emb.precompute(4096, torch.bfloat16)
    ids = torch.tensor(tok.encode_chat([{"role": "user", "content": PROMPT}]), device="cuda")
    with torch.no_grad():
        logits = model(ids, last_only=True, kv_cache=cache, start_pos=0)
        nxt = torch.argmax(logits[0]).view(1)
        pos = ids.shape[0]
        graph = decode_graph(model, cache, nxt, pos) if mode == "graph" else None
        clocks = []
        for i in range(WARM + STEPS):
            t0 = time.perf_counter()
            label = i >= WARM  # only measured steps get NVTX ranges
            if label:
                nvtx.range_push("step")
                nvtx.range_push("enqueue")
            if graph is not None:
                graph.step(pos + 1)
                token = graph.ids
            else:
                logits = model(nxt, last_only=True, kv_cache=cache, start_pos=pos)
                nxt = torch.argmax(logits[0]).view(1)
                token = nxt
            t1 = time.perf_counter()
            if label:
                nvtx.range_pop()
                nvtx.range_push("sync")
            int(token)  # the same per-step sync as generate()
            if label:
                clocks.append((t1 - t0, time.perf_counter() - t0))
            if label:
                nvtx.range_pop()
                nvtx.range_pop()
            pos += 1
    if timing:
        enq = statistics.median(c[0] for c in clocks) * 1e6
        wall = statistics.median(c[1] for c in clocks) * 1e6
        print(f"| {mode} (no profiler) | {wall:.0f} | {enq:.0f} | | | |")


def record() -> None:
    OUT.mkdir(exist_ok=True)
    for mode in ("eager", "graph"):
        cmd = ["nsys", "profile", "-t", "cuda,nvtx", "--cuda-graph-trace=node", "--force-overwrite", "true",
               "-o", str(OUT / f"decode_{mode}{SUFFIX}"), sys.executable, __file__, "run", mode]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def analyse() -> None:
    rows = {}
    for mode in ("eager", "graph"):
        rep = OUT / f"decode_{mode}{SUFFIX}.nsys-rep"
        db = OUT / f"decode_{mode}{SUFFIX}.sqlite"
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(db), str(rep)],
                       check=True, stdout=subprocess.DEVNULL)
        con = sqlite3.connect(db)
        names = dict(con.execute("SELECT id, value FROM StringIds"))

        def ranges(name):
            out = []
            for start, end, text, tid in con.execute("SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL"):
                if (text or names.get(tid)) == name:
                    out.append((start, end))
            return sorted(out)

        steps, enq = ranges("step"), ranges("enqueue")
        kernels = sorted(con.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL"))
        per = []
        ki = 0
        for (s, e), (es, ee) in zip(steps, enq):
            while ki < len(kernels) and kernels[ki][0] < s:
                ki += 1
            busy, n, j = 0, 0, ki
            while j < len(kernels) and kernels[j][0] < e:
                busy += min(kernels[j][1], e) - kernels[j][0]
                n += 1
                j += 1
            per.append(((e - s) / 1e3, (ee - es) / 1e3, busy / 1e3, n))
        med = lambda k: statistics.median(p[k] for p in per)  # noqa: E731
        rows[mode] = {"wall": med(0), "enqueue": med(1), "busy": med(2), "idle": med(0) - med(2), "kernels": med(3)}
        con.close()

    print(f"median over {STEPS} decode steps (µs; kernels = count per step)\n")
    print("| mode | wall | CPU enqueue | GPU busy | GPU idle | kernels |")
    print("|---|---|---|---|---|---|")
    for mode, r in rows.items():
        print(f"| {mode} | {r['wall']:.0f} | {r['enqueue']:.0f} | {r['busy']:.0f} | {r['idle']:.0f} | {r['kernels']:.0f} |")


# Name of the op each kernel runs, for the per-kernel table. cuBLAS GEMV kernels are all called
# "gemvx::kernel", so a GEMV is identified by what ran just before it in the layer's fixed order:
#   add_rmsnorm -> qkv -> qk_norm_rope -> attention (+merge) -> o -> add_rmsnorm -> gate_up -> silu -> down
GEMV_AFTER = {"qk_norm_rope": None, "attention": "o_proj", "merge": "o_proj", "silu_mul": "down_proj"}


def _op_name(short: str) -> str:
    table = [("gemvx", "gemv"), ("cutlass::device_kernel", "fp8_gemm"), ("_fp8_act_quant", "fp8_act_quant"),
             ("_add_rmsnorm", "add_rmsnorm"), ("_qk_norm_rope", "qk_norm_rope"),
             ("_silu_mul", "silu_mul"), ("BatchDecode", "attention"), ("MergeStates", "merge"),
             ("indexSelect", "rope cos/sin gather"), ("ArgMax", "argmax"),
             ("elementwise", "pos += 1")]
    for key, name in table:
        if key in short:
            return name
    return short


def kernels() -> None:
    """Per-kernel table of one graph decode step: time per op, bytes it must read, GB/s, % of
    the measured roofline. Median over the recorded steps of the per-step sum for each op."""
    import json
    cfg = json.loads((ROOT / "models" / MODEL / "config.json").read_text())
    roofline = json.loads((ROOT / "benchmarks/results/bandwidth_balanced.json").read_text())["roofline_read_gbs"]
    h, inter, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    hq, hkv, d, n_layers = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"]
    fp8 = "quantization_config" in cfg
    shapes = {"qkv_proj": ((hq + 2 * hkv) * d, h), "o_proj": (h, hq * d), "gate_up_proj": (2 * inter, h),
              "down_proj": (h, inter)}
    # bf16: 2 bytes per weight. FP8 (phase 6): 1 byte per weight + one fp32 scale per 128x128 block.
    weight_bytes = {k: n * kk + (n // 128) * (kk // 128) * 4 if fp8 else n * kk * 2 for k, (n, kk) in shapes.items()}
    weight_bytes["lm_head"] = vocab * h * 2  # bf16 in every checkpoint we run
    fp8_roles = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]  # fixed order inside a layer

    db = OUT / f"decode_graph{SUFFIX}.sqlite"
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    steps = sorted((s, e) for s, e, t, tid in con.execute(
        "SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL") if (t or names.get(tid)) == "step")
    per_step, counts, ctx_lens = [], {}, []
    for s, e in steps:
        rows = con.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL "
                           "WHERE start >= ? AND start < ? ORDER BY start", (s, e)).fetchall()
        times, n, prev, norms, n_fp8 = {}, {}, None, 0, 0
        gemvs = [i for i, r in enumerate(rows) if "gemvx" in names[r[2]]]
        for i, (a, b, sid) in enumerate(rows):
            op = _op_name(names[sid])
            if op == "fp8_gemm":
                op = fp8_roles[n_fp8 % 4]
                n_fp8 += 1
            if op == "add_rmsnorm":
                norms += 1
            if op == "gemv":
                if i == gemvs[-1]:
                    op = "lm_head"
                elif prev == "add_rmsnorm":
                    op = "qkv_proj" if norms % 2 == 1 else "gate_up_proj"
                else:
                    op = GEMV_AFTER.get(prev) or f"gemv after {prev}"
            times[op] = times.get(op, 0) + (b - a) / 1e3
            n[op] = n.get(op, 0) + 1
            prev = _op_name(names[sid])
        per_step.append(times)
        counts = n
    con.close()

    ops = sorted(per_step[0], key=lambda o: -statistics.median(t.get(o, 0) for t in per_step))
    total = statistics.median(sum(t.values()) for t in per_step)
    print(f"graph decode step, median over {len(per_step)} steps (nsys, --cuda-graph-trace=node); "
          f"roofline {roofline:.1f} GB/s\n")
    print("| op | kernels/step | time/step (µs) | share | bytes read/step | GB/s | % roofline |")
    print("|---|---|---|---|---|---|---|")
    gemv_t = gemv_b = 0.0
    for op in ops:
        t = statistics.median(x.get(op, 0) for x in per_step)
        if op in weight_bytes:
            nbytes = weight_bytes[op] * counts[op]
            gemv_t += t
            gemv_b += nbytes
            bw = nbytes / (t * 1e-6) / 1e9
            print(f"| {op} | {counts[op]} | {t:.1f} | {100 * t / total:.1f}% | {nbytes / 1e6:.1f} MB | {bw:.0f} | {100 * bw / roofline:.1f}% |")
        else:
            print(f"| {op} | {counts[op]} | {t:.1f} | {100 * t / total:.1f}% | | | |")
    bw = gemv_b / (gemv_t * 1e-6) / 1e9
    print(f"| **all GEMVs** | {sum(counts[o] for o in weight_bytes)} | {gemv_t:.1f} | {100 * gemv_t / total:.1f}% "
          f"| {gemv_b / 1e9:.3f} GB | {bw:.0f} | {100 * bw / roofline:.1f}% |")
    print(f"| **total GPU busy** | {sum(counts.values())} | {total:.1f} | 100% | | | |")


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1] == "run":
        run_mode(sys.argv[2])
    elif sys.argv[1] == "timing":
        for m in ("eager", "graph"):
            run_mode(m, timing=True)
    elif sys.argv[1] == "record":
        record()
    elif sys.argv[1] == "kernels":
        kernels()
    else:
        analyse()
