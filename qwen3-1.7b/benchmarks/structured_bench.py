"""Structured output cost (phase 4, sub-step 6). Writes benchmarks/results/structured_<label>.json.

    uv run python benchmarks/structured_bench.py [--label NAME]

C requests start together (C = 1, 16, 64), Qwen3-1.7B, temperature 1.0 with per-request seeds.
Three modes, interleaved, 5 rounds each after a warmup round:
  free       no grammar, 96 tokens (ignore_eos)
  json       a JSON schema with a long free-text field, so outputs are ~60-150 tokens
  json_sync  same, but the engine waits for the forward pass before filling the bitmasks
             (no CPU/GPU overlap)
Measured: the median duration of decode-only steps (every scheduled request has 1 new token),
taken between consecutive step ends (each step ends with the host reading its tokens).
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

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "maxLength": 80},
        "year": {"type": "integer", "minimum": 1900, "maximum": 2100},
        "genres": {"type": "array", "items": {"type": "string", "maxLength": 20}, "maxItems": 4},
        "summary": {"type": "string", "maxLength": 400},
        "rating": {"type": "number", "minimum": 0, "maximum": 10},
    },
    "required": ["title", "year", "genres", "summary", "rating"],
    "additionalProperties": False,
}


def run(eng, prompt, C, mode, seed):
    eng.grammar_overlap = mode != "json_sync"
    ps = [SamplingParams(max_new_tokens=96, ignore_eos=True, temperature=1.0, seed=seed + i) if mode == "free"
          else SamplingParams(max_new_tokens=400, temperature=1.0, seed=seed + i, json_schema=SCHEMA)
          for i in range(C)]
    reqs = [eng.add_request(prompt, p) for p in ps]
    torch.cuda.synchronize()
    steps, last = [], time.perf_counter()
    while eng.has_unfinished():
        eng.step()
        now = time.perf_counter()
        if all(n == 1 for n in eng.last_step_tokens):
            steps.append(now - last)
        last = now
    if mode != "free":
        for r in reqs:
            json.loads(r.text)  # every output must parse (the tests check the schema itself)
    return steps, sum(len(r.output_ids) for r in reqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="default")
    ap.add_argument("--concurrency", default="1,16,64")
    args = ap.parse_args()
    M = ROOT / "models/Qwen3-1.7B"
    tok = Qwen3Tokenizer(M)
    model, _ = build_model(M, "cuda", torch.bfloat16, engine=EngineConfig())  # CUDA graphs on
    eng = LLMEngine(model, tok.eos_token_ids, tokenizer=tok)
    prompt = tok.encode_chat([{"role": "user", "content": "Invent a film and describe it as JSON with a long summary."}],
                             enable_thinking=False)
    modes = ["free", "json", "json_sync"]
    rows = []
    for C in map(int, args.concurrency.split(",")):
        for m in modes:
            run(eng, prompt, C, m, seed=999)  # warmup (grammar compiled and cached here)
        res = {m: ([], 0) for m in modes}
        for rnd in range(5):
            for m in modes:
                st, ntok = run(eng, prompt, C, m, seed=rnd * 1000)
                res[m] = (res[m][0] + st, res[m][1] + ntok)
        base = statistics.median(res["free"][0])
        for m in modes:
            med = statistics.median(res[m][0])
            r = {"concurrency": C, "mode": m, "decode_step_ms": med * 1e3, "vs_free": med / base - 1,
                 "decode_steps": len(res[m][0]), "output_tokens": res[m][1]}
            rows.append(r)
            print(f"C={C:<3} {m:10s} decode step {r['decode_step_ms']:6.2f} ms ({r['vs_free']:+.1%})  "
                  f"{r['decode_steps']} steps, {r['output_tokens']} tokens", flush=True)
    out = ROOT / f"benchmarks/results/structured_{args.label}.json"
    out.write_text(json.dumps({"rows": rows, "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30}, indent=1))
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; wrote {out}")


if __name__ == "__main__":
    main()
