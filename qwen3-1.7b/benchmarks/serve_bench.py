"""Load benchmark against the running HTTP server (phase 5, sub-step 6), modelled on `vllm bench serve`.

    uv run python scripts/serve.py &                         # the server, Qwen3-1.7B, defaults
    uv run python benchmarks/serve_bench.py --concurrency 1,64 --label phase5_http
    uv run python benchmarks/serve_bench.py --request-rate 8 --num-requests 200 --label phase5_poisson

Workload: the same as benchmarks/serving_bench.py (phase 3/4), so the two can be compared:
chat prompts of 64-512 tokens cut from the CLAUDE.md files (same seeds), 128 output tokens
(ignore_eos), greedy, detokenized (as serving_bench --text --no-stop). With --stop, a stop string
that never matches is added (serving_bench --text): the detokenizer then holds back the last
len(stop) - 1 characters of the text (phase 4, as vLLM does), which delays the first visible text
by ~4-5 tokens; the in-process benchmark stamps tokens, not text, so compare without --stop. Prompts are sent to /v1/completions as token ids, as vLLM's benchmark
does with its random dataset: tokenization does not enter the comparison.

Modes:
  closed loop (--concurrency): C requests in flight at all times; 4*C requests (at least 8) per
      run, 1 warmup + 5 measured runs; throughput is the median over runs.
  open loop (--request-rate R): requests arrive as a Poisson process (exponential gaps, mean
      1/R s, fixed seed) whatever the server's state, like real independent users. One run of
      --num-requests after a warmup; reports the achieved throughput.

Metric definitions (vLLM's, measured in this client process, so they include HTTP and SSE):
  TTFT  request sent -> first SSE chunk that carries text
  TPOT  per request: (E2E - TTFT) / (output tokens - 1), output tokens from the usage chunk
  ITL   time between consecutive text chunks of a request (one chunk = one token here, unless
        the detokenizer held text back: then a gap covers more than one token)
  E2E   request sent -> last chunk
p50 / p90 / p99 over all requests (TTFT, TPOT, E2E) and all gaps (ITL) of the measured runs.
Writes benchmarks/results/serve_<label>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

import httpx2 as httpx  # the HTTP client the openai package depends on

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402
from serving_bench import NEW, RUNS, make_prompts, pct  # noqa: E402  (same workload)

STOP = "@@never@@ </answer>"  # serving_bench --text uses the same string


async def one_request(client: httpx.AsyncClient, url: str, model: str, prompt: list[int], stop: bool = False) -> dict:
    body = {"model": model, "prompt": prompt, "max_tokens": NEW, "ignore_eos": True, "temperature": 0,
            "top_p": 1.0, "top_k": 0, "stop": [STOP] if stop else [], "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    stamps, n_out = [], None
    async with client.stream("POST", url, json=body) as r:
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {(await r.aread())[:300]!r}")
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            msg = json.loads(line[6:])
            if "error" in msg:
                raise RuntimeError(msg["error"])
            if msg.get("usage"):
                n_out = msg["usage"]["completion_tokens"]
            if msg["choices"] and msg["choices"][0]["text"]:
                stamps.append(time.perf_counter())
    end = time.perf_counter()
    ttft = stamps[0] - t0
    return {"ttft": ttft, "e2e": end - t0, "itl": [b - a for a, b in zip(stamps, stamps[1:])],
            "tpot": (end - t0 - ttft) / (n_out - 1), "out": n_out}


async def closed_loop(client, url, model, prompts, C, stop):
    queue = list(prompts)
    results = []

    async def worker():
        while queue:
            results.append(await one_request(client, url, model, queue.pop(0), stop))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(C)))
    return time.perf_counter() - t0, results


async def open_loop(client, url, model, prompts, rate, seed, stop):
    rnd = random.Random(seed)
    tasks = []
    t0 = time.perf_counter()
    for p in prompts:
        tasks.append(asyncio.create_task(one_request(client, url, model, p, stop)))
        await asyncio.sleep(rnd.expovariate(rate))
    results = await asyncio.gather(*tasks)
    return time.perf_counter() - t0, results


def summarize(walls) -> dict:
    tputs = [sum(r["out"] for r in rs) / w for w, rs in walls]
    allr = [r for _, rs in walls for r in rs]
    row = {"throughput_tok_s": statistics.median(tputs), "runs_tok_s": tputs, "requests": len(allr)}
    for k in ("ttft", "tpot", "e2e"):
        xs = [r[k] for r in allr]
        row.update({f"{k}_p{q}_ms": pct(xs, q / 100) * 1e3 for q in (50, 90, 99)})
    itl = [g for r in allr for g in r["itl"]]
    row.update({f"itl_p{q}_ms": pct(itl, q / 100) * 1e3 for q in (50, 90, 99)})
    assert all(r["out"] == NEW for r in allr), "every request must produce exactly NEW tokens"
    return row


def fmt(row) -> str:
    return (f"{row['throughput_tok_s']:7.1f} tok/s  TTFT p50 {row['ttft_p50_ms']:6.1f} p99 {row['ttft_p99_ms']:7.1f} ms  "
            f"TPOT p50 {row['tpot_p50_ms']:5.2f} p99 {row['tpot_p99_ms']:6.2f} ms  "
            f"ITL p50 {row['itl_p50_ms']:5.2f} p99 {row['itl_p99_ms']:6.2f} ms  E2E p50 {row['e2e_p50_ms']:7.1f} ms")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen3-1.7B", help="served model name")
    ap.add_argument("--concurrency", default=None, help="closed loop, e.g. 1,4,16,64")
    ap.add_argument("--request-rate", type=float, default=None, help="open loop: requests per second")
    ap.add_argument("--num-requests", type=int, default=200)
    ap.add_argument("--label", default="phase5_http")
    ap.add_argument("--stop", action="store_true", help="add a stop string that never matches (text hold-back)")
    args = ap.parse_args()
    if (args.concurrency is None) == (args.request_rate is None):
        ap.error("give exactly one of --concurrency / --request-rate")
    tok = Qwen3Tokenizer(ROOT / "models/Qwen3-1.7B")
    url = f"{args.base_url}/v1/completions"
    limits = httpx.Limits(max_connections=1024, max_keepalive_connections=1024)
    out = {"base_url": args.base_url, "stop_string": args.stop, "rows": []}
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0), limits=limits) as client:
        if args.concurrency:
            for C in map(int, args.concurrency.split(",")):
                n = max(8, 4 * C)
                await closed_loop(client, url, args.model, make_prompts(tok, n, seed=1000 + C), C, args.stop)  # warmup
                walls = [await closed_loop(client, url, args.model, make_prompts(tok, n, seed=C * 10 + i), C, args.stop)
                         for i in range(RUNS)]
                row = {"mode": "closed", "concurrency": C, **summarize(walls)}
                out["rows"].append(row)
                print(f"C={C:<3d} " + fmt(row), flush=True)
        else:
            n, R = args.num_requests, args.request_rate
            await open_loop(client, url, args.model, make_prompts(tok, min(n, 32), seed=7), R, 7, args.stop)  # warmup
            wall, rs = await open_loop(client, url, args.model, make_prompts(tok, n, seed=8), R, 8, args.stop)
            row = {"mode": "poisson", "request_rate": R, **summarize([(wall, rs)])}
            out["rows"].append(row)
            print(f"rate={R:g}/s " + fmt(row), flush=True)
        metrics = (await client.get(f"{args.base_url}/metrics")).text
    out["server_metrics"] = [ln for ln in metrics.splitlines() if ln and not ln.startswith("#")]
    path = ROOT / f"benchmarks/results/serve_{args.label}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    asyncio.run(main())
