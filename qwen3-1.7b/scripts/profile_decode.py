"""Nsight Systems profile of decode steps: eager vs CUDA graph (phase 2, sub-step 6).

Two steps in one command:

    # 1. record (one run per mode; writes profiles/decode_<mode>.nsys-rep, git-ignored)
    uv run python scripts/profile_decode.py record
    # 2. analyse the recordings (exports SQLite and prints the per-step table)
    uv run python scripts/profile_decode.py analyse
    # 3. the same steps WITHOUT the profiler: host-side wall and enqueue times
    uv run python scripts/profile_decode.py timing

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

    tok = Qwen3Tokenizer(ROOT / "models/Qwen3-1.7B")
    model, _ = build_model(ROOT / "models/Qwen3-1.7B", "cuda", torch.bfloat16,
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
               "-o", str(OUT / f"decode_{mode}"), sys.executable, __file__, "run", mode]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def analyse() -> None:
    rows = {}
    for mode in ("eager", "graph"):
        rep = OUT / f"decode_{mode}.nsys-rep"
        db = OUT / f"decode_{mode}.sqlite"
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


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1] == "run":
        run_mode(sys.argv[2])
    elif sys.argv[1] == "timing":
        for m in ("eager", "graph"):
            run_mode(m, timing=True)
    elif sys.argv[1] == "record":
        record()
    else:
        analyse()
