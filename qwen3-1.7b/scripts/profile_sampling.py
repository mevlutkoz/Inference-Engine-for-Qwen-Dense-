"""Nsight Systems view of the sampler kernels (phase 4, sub-step 7).

    uv run python scripts/profile_sampling.py record    # writes profiles/sampling.nsys-rep (git-ignored)
    uv run python scripts/profile_sampling.py kernels   # per-mode kernel table

Real logits: Qwen3-1.7B's next-token logits for 64 different chat prompts (one engine step).
Each sampling mode then runs the sampler on those [64, 151936] bf16 logits 50 times, each call
in an NVTX range named after the mode; the table gives, per mode, the GPU time of one call
(median) and its kernels.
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
B, WARM, CALLS = 64, 10, 50
QWEN3 = dict(temperature=0.6, top_k=20, top_p=0.95)
MODES = {
    "greedy": dict(),
    "temp_0.7": dict(temperature=0.7),
    "top_p_0.9": dict(temperature=0.7, top_p=0.9),
    "min_p_0.05": dict(temperature=0.7, min_p=0.05),
    "qwen3": QWEN3,
    "qwen3_seeded": dict(QWEN3, seed=0),
    "qwen3_penalties": dict(QWEN3, presence_penalty=1.5, repetition_penalty=1.05),
    "qwen3_logprobs5": dict(QWEN3, logprobs=5),
}


def run() -> None:
    import torch
    import torch.cuda.nvtx as nvtx

    sys.path.insert(0, str(ROOT))
    from qengine.config import EngineConfig
    from qengine.engine.llm_engine import LLMEngine
    from qengine.model.qwen3 import build_model
    from qengine.sampling import SamplingParams
    from qengine.sampling.logprobs import compute_logprobs, to_host
    from qengine.tokenizer import Qwen3Tokenizer

    M = ROOT / "models/Qwen3-1.7B"
    tok = Qwen3Tokenizer(M)
    model, _ = build_model(M, "cuda", torch.bfloat16, engine=EngineConfig())
    eng = LLMEngine(model, tok.eos_token_ids)
    topics = ["the sea", "a city", "music", "rain", "a robot", "coffee", "mountains", "time"]
    prompts = [tok.encode_chat([{"role": "user", "content": f"Write sentence {i} about {topics[i % 8]}."}],
                               enable_thinking=False) for i in range(B)]
    reqs = eng.generate(prompts, SamplingParams(max_new_tokens=1, keep_logits=True))
    logits = torch.stack([r.step_logits[0] for r in reqs]).to("cuda", torch.bfloat16)
    for r, p in zip(reqs, prompts):  # the penalty mode sees each prompt plus its first token
        r.token_ids = p + r.output_ids
    sampler = eng.sampler
    for name, kw in MODES.items():
        ps = [SamplingParams(**{**kw, **({"seed": i} if "seed" in kw else {})}) for i in range(B)]
        steps = [1] * B
        for k in range(WARM + CALLS):
            if k == WARM:
                torch.cuda.synchronize()
            if k >= WARM:
                nvtx.range_push(name)
            t = sampler(logits, ps, steps, reqs)
            lg = compute_logprobs(logits, t, ps)
            tl = t.tolist()
            if lg is not None:
                to_host(lg, tl, ps)
            if k >= WARM:
                nvtx.range_pop()
        for r in reqs:
            sampler.release(r.request_id)


def record() -> None:
    OUT.mkdir(exist_ok=True)
    cmd = ["nsys", "profile", "-t", "cuda,nvtx", "--force-overwrite", "true", "-o", str(OUT / "sampling"),
           sys.executable, __file__, "run"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def _short(name: str) -> str:
    for key, short in [("_seeded_race", "seeded race (ours)"), ("_penalty", "penalties (ours)"),
                       ("_temp_softmax", "temperature softmax (ours)"), ("_lse_rank", "logsumexp+rank (ours)"),
                       ("TopPSampling", "FlashInfer top-p sampling"), ("TopKTopPSampling", "FlashInfer top-k/top-p sampling"),
                       ("SamplingFromProb", "FlashInfer sampling from probs"), ("ArgMax", "argmax"),
                       ("mbtopk", "torch.topk (radix)"), ("sbtopk", "torch.topk (radix)"), ("Softmax", "torch.softmax"),
                       ("softmax", "torch.softmax"), ("cumsum", "cumsum"), ("scan", "cumsum"), ("gather", "gather"),
                       ("index", "index ops"), ("copy", "copy/convert"), ("elementwise", "elementwise"),
                       ("reduce", "reduction")]:
        if key.lower() in name.lower():
            return short
    return name[:60]


def kernels() -> None:
    rep, db = OUT / "sampling.nsys-rep", OUT / "sampling.sqlite"
    subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", str(db), str(rep)],
                   check=True, stdout=subprocess.DEVNULL)
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    ranges: dict[str, list] = {}
    for s, e, t, tid in con.execute("SELECT start, end, text, textId FROM NVTX_EVENTS WHERE end IS NOT NULL"):
        label = t or names.get(tid)
        if label in MODES:
            ranges.setdefault(label, []).append((s, e))
    print(f"B={B}, real Qwen3-1.7B logits [64, 151936] bf16; GPU time per sampler call (+ logprobs, if asked), "
          f"median of {CALLS} calls\n")
    print("| mode | GPU µs/call | wall µs/call | kernels (µs/call) |")
    print("|---|---|---|---|")
    for mode in MODES:
        per_call, walls, parts = [], [], {}
        for s, e in ranges[mode]:
            walls.append((e - s) / 1e3)
            rows = con.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL "
                               "WHERE start >= ? AND start < ?", (s, e)).fetchall()
            per_call.append(sum(b - a for a, b, _ in rows) / 1e3)
            for a, b, sid in rows:
                k = _short(names[sid])
                parts[k] = parts.get(k, 0) + (b - a) / 1e3 / len(ranges[mode])
        top = ", ".join(f"{k} {v:.0f}" for k, v in sorted(parts.items(), key=lambda x: -x[1]) if v >= 5)
        print(f"| {mode} | {statistics.median(per_call):.0f} | {statistics.median(walls):.0f} | {top} |")
    con.close()


if __name__ == "__main__":
    os.chdir(ROOT)
    {"run": run, "record": record, "kernels": kernels}[sys.argv[1]]()
