"""Sampling cost inside the engine (phase 4, sub-step 7). Writes benchmarks/results/sampling_<label>.json.

    uv run python benchmarks/sampling_bench.py [--label NAME] [--concurrency 1,16,64]

Qwen3-1.7B, full engine with CUDA graphs. B copies of a chat prompt start together and decode
96 tokens (ignore_eos). Per mode, the median duration of decode-only steps (every scheduled
request has 1 new token), between consecutive step ends; modes interleaved, 1 warmup + 5
rounds. "vs greedy" compares with the all-greedy run of the same round set.

Modes (each request of the batch has the same parameters):
  greedy            argmax only (the phase 1-3 path)
  temp_0.7          temperature only: softmax + inverse-CDF over the full vocabulary
  top_p_0.9         FlashInfer's fused sort-free top-k/top-p over the full vocabulary
  min_p_0.05        softmax, min-p mask, inverse CDF
  qwen3             T 0.6, top-k 20, top-p 0.95 (Qwen3's recommended thinking-mode settings): top-k path
  qwen3_seeded      the same with per-request seeds: our Triton race kernel
  qwen3_penalties   qwen3 + presence 1.5 + repetition 1.05 (slot counts, penalty kernel, fp32 top-k)
  qwen3_logprobs5   qwen3 + 5 logprobs per token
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
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.llm_engine import LLMEngine  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.sampling import SamplingParams  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402

NEW = 96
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


def run(eng, prompt, B, kw):
    ps = [SamplingParams(max_new_tokens=NEW, ignore_eos=True, **{**kw, **({"seed": i} if "seed" in kw else {})})
          for i in range(B)]
    for p in ps:
        eng.add_request(prompt, p)
    torch.cuda.synchronize()
    steps, last = [], time.perf_counter()
    while eng.has_unfinished():
        eng.step()
        now = time.perf_counter()
        if all(n == 1 for n in eng.last_step_tokens):
            steps.append(now - last)
        last = now
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="default")
    ap.add_argument("--concurrency", default="1,16,64")
    args = ap.parse_args()
    M = ROOT / "models/Qwen3-1.7B"
    tok = Qwen3Tokenizer(M)
    model, _ = build_model(M, "cuda", torch.bfloat16, engine=EngineConfig())
    eng = LLMEngine(model, tok.eos_token_ids)
    prompt = tok.encode_chat([{"role": "user", "content": "Write a short story about a lighthouse keeper."}],
                             enable_thinking=False)
    rows = []
    for B in map(int, args.concurrency.split(",")):
        for kw in MODES.values():
            run(eng, prompt, B, kw)  # warmup
        res = {m: [] for m in MODES}
        for _ in range(5):
            for m, kw in MODES.items():
                res[m] += run(eng, prompt, B, kw)
        base = statistics.median(res["greedy"])
        for m in MODES:
            med = statistics.median(res[m])
            r = {"batch": B, "mode": m, "decode_step_ms": med * 1e3, "tok_s": B / med, "vs_greedy": med / base - 1,
                 "decode_steps": len(res[m])}
            rows.append(r)
            print(f"B={B:<3} {m:16s} step {r['decode_step_ms']:6.2f} ms  {r['tok_s']:7.1f} tok/s  "
                  f"({r['vs_greedy']:+.1%} vs greedy)", flush=True)
    out = ROOT / f"benchmarks/results/sampling_{args.label}.json"
    out.write_text(json.dumps({"rows": rows, "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30}, indent=1))
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; wrote {out}")


if __name__ == "__main__":
    main()
