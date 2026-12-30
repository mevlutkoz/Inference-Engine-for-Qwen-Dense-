"""Serving benchmark at a fixed concurrency (phase 3, sub-step 7).

    uv run python benchmarks/serving_bench.py [--model Qwen3-4B-Instruct-2507-FP8] [--batch-invariant] [--label NAME] [--logprobs N] [--text] [--sampling qwen3]

A closed loop: C requests are in flight at all times; when one finishes, the next waiting one
is added (like C users who each send a new request as soon as the previous answer is done).
Prompts are chat messages of 64-512 tokens cut from this repo's CLAUDE.md (fixed seed), the
answer is 128 tokens (ignore_eos, so every run does the same work). The engine is the full
phase 3 engine: profiled KV pool, token budget 2048, chunked prefill, prefix caching, decode
CUDA graphs.

Per concurrency C (1, 4, 16, 64): 4*C requests (at least 8), 1 warmup + 5 measured runs.
  throughput  = output tokens / wall time of the run (median over runs)
  TTFT        = add_request -> first token of that request (includes queueing behind other
                requests' prefills, as a user would see it)
  ITL         = time between two consecutive tokens of one request
  p50 / p99 over all requests (TTFT) and all gaps (ITL) of the 5 runs.
  % of ceiling: throughput / the decode-only bandwidth ceiling at batch C with the run's average
  context (weights + C contexts of KV read per step). It counts prefill time against us, so it
  is lower than the batch_decode_bench numbers.
Writes benchmarks/results/serving_<label>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from ceiling import bytes_per_decode_token  # noqa: E402
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.llm_engine import LLMEngine  # noqa: E402
from qengine.engine.request import RequestStatus, SamplingParams  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402

CONCURRENCY = (1, 4, 16, 64)
NEW = 128
RUNS = 5


def make_prompts(tok, n, seed):
    """n chat prompts of 64-512 text tokens taken from different places of CLAUDE.md: different
    prefixes, so the prefix cache only shares the chat template's first tokens."""
    text = tok.encode((ROOT.parent / "CLAUDE.md").read_text() + (ROOT / "CLAUDE.md").read_text())
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        L = rnd.randint(64, 512)
        s = rnd.randint(0, len(text) - L)
        out.append(tok.encode_chat([{"role": "user", "content": tok.decode(text[s:s + L]) + "\n\nSummarize."}],
                                   enable_thinking=False))
    return out


def run(eng, prompts, C, params=None):
    """Closed loop at concurrency C. Returns wall time, per-request TTFTs, all ITL gaps."""
    params = params or SamplingParams(max_new_tokens=NEW, ignore_eos=True)
    queue = list(prompts)
    live = {}  # request -> [add time, token timestamps]
    done = []
    steps = []  # (seconds, tokens in the step, prefill tokens in the step)
    t0 = time.perf_counter()
    while queue or live:
        while queue and len(live) < C:
            r = eng.add_request(queue.pop(0), params)
            live[r] = [time.perf_counter(), []]
        ts = time.perf_counter()
        eng.step()  # ends with .tolist() of the sampled ids: the GPU work of the step is done
        now = time.perf_counter()
        ns = eng.last_step_tokens
        # a request whose prompt is not done yet is prefilling, even with a 1-token chunk; a
        # running request's 1-token step is a decode
        steps.append((now - ts, sum(ns), sum(n for n in ns if n > 1)))
        for r in list(live):
            stamps = live[r][1]
            while len(stamps) < len(r.output_ids):
                stamps.append(now)
            if r.status == RequestStatus.FINISHED:
                done.append(live.pop(r))
    wall = time.perf_counter() - t0
    ttft = [s[0] - a for a, s in done]
    itl = [b - a for _, s in done for a, b in zip(s, s[1:])]
    # phase 5: TPOT per request, as vLLM defines it (first to last token / (tokens - 1))
    tpot = [(s[-1] - s[0]) / (len(s) - 1) for _, s in done if len(s) > 1]
    ctx = statistics.mean(len(p) for p in prompts) + NEW / 2
    return wall, ttft, itl, sum(len(s) for _, s in done), ctx, steps, tpot


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-invariant", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--logprobs", type=int, default=None, help="phase 4: every request asks for N logprobs")
    ap.add_argument("--sampling", choices=["greedy", "qwen3"], default="greedy",
                    help="phase 4: qwen3 = temperature 0.6, top-k 20, top-p 0.95 (Qwen3's recommended settings)")
    ap.add_argument("--text", action="store_true",
                    help="phase 4: engine with a tokenizer (detokenization) and a stop string that never matches")
    ap.add_argument("--no-stop", action="store_true",
                    help="phase 5: with --text, no stop string (the HTTP benchmark's default workload)")
    ap.add_argument("--max-batched-tokens", type=int, default=2048, help="token budget per step")
    ap.add_argument("--concurrency", default=",".join(map(str, CONCURRENCY)))
    ap.add_argument("--model", default="Qwen3-1.7B", help="folder under models/ (phase 6: FP8 checkpoints)")
    ap.add_argument("--kv-cache-dtype", choices=["auto", "fp8"], default="auto", help="phase 6: fp8 = E4M3 KV cache")
    args = ap.parse_args()
    label = args.label or ("batch_invariant" if args.batch_invariant else "default")
    if args.max_batched_tokens != 2048 and not args.label:
        label += f"_budget{args.max_batched_tokens}"
    if args.kv_cache_dtype != "auto" and not args.label:
        label += f"_kv{args.kv_cache_dtype}"
    if args.model != "Qwen3-1.7B" and not args.label:
        label = f"{args.model}_{label}"
    model_dir = ROOT / "models" / args.model
    tok = Qwen3Tokenizer(model_dir)
    model, _ = build_model(model_dir, "cuda", torch.bfloat16,
                           engine=EngineConfig(batch_invariant=args.batch_invariant))
    # profiled pool, max 64 seqs, decode graphs
    eng = LLMEngine(model, tok.eos_token_ids, max_batched_tokens=args.max_batched_tokens,
                    tokenizer=tok if args.text else None,
                    kv_cache_dtype=torch.float8_e4m3fn if args.kv_cache_dtype == "fp8" else None)
    bw = json.loads((ROOT / "benchmarks/results/bandwidth_balanced.json").read_text())["roofline_read_gbs"] * 1e9
    b = bytes_per_decode_token(model_dir)
    print(f"KV pool {eng.cache.pool.num_blocks} blocks ({eng.cache.pool.num_blocks * 16} positions)", flush=True)
    rows = []
    for C in map(int, args.concurrency.split(",")):
        n = max(8, 4 * C)
        sampling = dict(temperature=0.6, top_k=20, top_p=0.95) if args.sampling == "qwen3" else {}
        params = SamplingParams(max_new_tokens=NEW, ignore_eos=True, logprobs=args.logprobs, **sampling,
                                stop=["@@never@@ </answer>"] if args.text and not args.no_stop else [])
        run(eng, make_prompts(tok, n, seed=1000 + C), C, params)  # warmup (other prompts)
        torch.cuda.reset_peak_memory_stats()
        walls, tputs, ttft, itl, steps, tpot = [], [], [], [], [], []
        for i in range(RUNS):
            prompts = make_prompts(tok, n, seed=C * 10 + i)
            wall, t, g, ntok, ctx, st, tp = run(eng, prompts, C, params)
            tpot += tp
            steps += st
            walls.append(wall)
            tputs.append(ntok / wall)
            ttft += t
            itl += g
        tput = statistics.median(tputs)
        ceiling = C / ((b["weights_per_token"] + C * ctx * b["kv_per_context_token"]) / bw)
        row = {"concurrency": C, "requests": n, "throughput_tok_s": tput, "runs_tok_s": tputs,
               "ttft_p50_ms": pct(ttft, .5) * 1e3, "ttft_p99_ms": pct(ttft, .99) * 1e3,
               "itl_p50_ms": pct(itl, .5) * 1e3, "itl_p99_ms": pct(itl, .99) * 1e3,
               "tpot_p50_ms": pct(tpot, .5) * 1e3, "tpot_p99_ms": pct(tpot, .99) * 1e3,
               "avg_context": ctx, "ceiling_tok_s": ceiling, "pct_of_ceiling": tput / ceiling,
               "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
               "preemptions": eng.scheduler.num_preemptions}
        # where the time goes: decode-only steps vs steps that carry prefill tokens
        dec = [x for x in steps if x[2] == 0]
        mix = [x for x in steps if x[2] > 0]
        T = sum(x[0] for x in steps)
        row["steps"] = {
            "decode_only": len(dec), "with_prefill": len(mix),
            "time_share_with_prefill": sum(x[0] for x in mix) / T,
            "decode_only_step_ms_median": statistics.median(x[0] for x in dec) * 1e3 if dec else None,
            "with_prefill_step_ms_median": statistics.median(x[0] for x in mix) * 1e3 if mix else None,
            "prefill_tokens_per_run": sum(x[2] for x in mix) / RUNS,
            "decode_tokens_per_run": (sum(x[1] for x in steps) - sum(x[2] for x in steps)) / RUNS,
        }
        rows.append(row)
        sd = row["steps"]
        print(f"      steps: {sd['decode_only']} decode-only (median {sd['decode_only_step_ms_median'] or 0:.2f} ms), "
              f"{sd['with_prefill']} with prefill (median {sd['with_prefill_step_ms_median'] or 0:.1f} ms) = "
              f"{sd['time_share_with_prefill']:.0%} of the time; per run {sd['prefill_tokens_per_run']:.0f} "
              f"prefill + {sd['decode_tokens_per_run']:.0f} decode tokens", flush=True)
        print(f"C={C:<3d} {tput:7.1f} tok/s ({tput / rows[0]['throughput_tok_s']:5.1f}x first row, "
              f"{row['pct_of_ceiling']:.1%} of ceiling {ceiling:.0f})  "
              f"TTFT p50 {row['ttft_p50_ms']:6.1f} p99 {row['ttft_p99_ms']:6.1f} ms  "
              f"ITL p50 {row['itl_p50_ms']:5.2f} p99 {row['itl_p99_ms']:6.2f} ms  "
              f"TPOT p50 {row['tpot_p50_ms']:5.2f} ms  "
              f"peak {row['peak_gib']:.2f} GiB", flush=True)
    out = ROOT / f"benchmarks/results/serving_{label}.json"
    out.write_text(json.dumps({"model": args.model, "kv_blocks": eng.cache.pool.num_blocks, "max_batched_tokens": args.max_batched_tokens,
                               "kv_cache_dtype": args.kv_cache_dtype, "batch_invariant": args.batch_invariant, "rows": rows}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
