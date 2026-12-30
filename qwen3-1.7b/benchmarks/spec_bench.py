"""Speculative decoding benchmark (phase 7): batch-size-1 decode speed and acceptance per task.

One method + k per process (the caller loops), so every configuration starts from a fresh GPU:

    uv run python benchmarks/spec_bench.py --method none
    uv run python benchmarks/spec_bench.py --method ngram  --k 4
    uv run python benchmarks/spec_bench.py --method eagle3 --k 3
    uv run python benchmarks/spec_bench.py --method draft  --k 3

Tasks (3 prompts each, greedy, non-thinking chat template, 256 new tokens):
    chat       open questions: little to copy, the proposer must predict
    code       edit a given function: the answer repeats much of the prompt
    summarize  summarize a WikiText article: copies names and phrases

Decode speed = (generated tokens - 1) / (time from the first token to the last): the prefill is
left out, it is the same for every method. Each prompt: 1 warmup + 5 timed runs, median. The
acceptance length (tokens per target forward = emitted / verify steps) comes from the engine's
counters. Results: benchmarks/results/spec_<method>_k<k>.json.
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

import qengine  # noqa: E402,F401
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.llm_engine import LLMEngine  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.sampling.params import SamplingParams  # noqa: E402
from qengine.spec_decode.decoder import SpecConfig  # noqa: E402
from qengine.tokenizer.tokenizer import Qwen3Tokenizer  # noqa: E402

M = ROOT / "models"
WIKI = M / "datasets/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"
NEW = 256
REPS = 5

CODE = [
    "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n"
    "            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n"
    "    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n",
    "class Stack:\n    def __init__(self):\n        self.items = []\n    def push(self, x):\n        self.items.append(x)\n"
    "    def pop(self):\n        if not self.items:\n            raise IndexError('pop from empty stack')\n"
    "        return self.items.pop()\n    def peek(self):\n        return self.items[-1]\n    def __len__(self):\n"
    "        return len(self.items)\n",
    "def word_counts(path):\n    counts = {}\n    with open(path) as f:\n        for line in f:\n"
    "            for w in line.lower().split():\n                w = w.strip('.,;:!?')\n                if w:\n"
    "                    counts[w] = counts.get(w, 0) + 1\n    return sorted(counts.items(), key=lambda kv: -kv[1])\n",
]
CHAT = [
    "Explain in a few paragraphs why the sky is blue.",
    "What are the main differences between a cat and a dog as pets? Give a balanced answer.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
]


def articles(n: int = 3) -> list[str]:
    """The first n WikiText-2 test articles (" = Title = " headings), cut to ~2500 characters."""
    import pyarrow.parquet as pq

    rows = pq.read_table(WIKI).column("text").to_pylist()
    arts, cur = [], []
    for line in rows:
        if line.startswith(" = ") and not line.startswith(" = = ") and cur:
            arts.append("".join(cur))
            cur = []
        cur.append(line)
    return [a.strip()[:2500] for a in arts[:n]]


def prompts() -> dict[str, list[str]]:
    return {
        "chat": CHAT,
        "code": ["Rewrite this Python code with type hints and docstrings; keep everything else the same:\n\n" + c
                 for c in CODE],
        "summarize": ["Summarize the following article in one paragraph:\n\n" + a for a in articles()],
    }


def run_one(eng, ids) -> tuple[int, float, dict]:
    if eng.spec is not None:
        eng.spec.stats = {k: 0 for k in eng.spec.stats}
    req = eng.add_request(ids, SamplingParams(max_new_tokens=NEW, ignore_eos=False))
    eng.step()  # the prefill (and the first token)
    torch.cuda.synchronize()
    t = time.perf_counter()
    while eng.has_unfinished():
        eng.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    st = dict(eng.spec.stats) if eng.spec is not None else {}
    return len(req.output_ids), dt, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["none", "ngram", "eagle3", "draft"], required=True)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    target = M / "Qwen3-1.7B"
    tok = Qwen3Tokenizer(target)
    model, _ = build_model(target, "cuda", torch.bfloat16, engine=EngineConfig())
    spec = None
    if a.method == "ngram":
        spec = SpecConfig("ngram", a.k)
    elif a.method == "eagle3":
        spec = SpecConfig("eagle3", a.k, draft_dir=str(M / "Qwen3-1.7B_eagle3"))
    elif a.method == "draft":
        spec = SpecConfig("draft", a.k, draft_dir=str(M / "Qwen3-0.6B"))
    eng = LLMEngine(model, tok.eos_token_ids, max_num_seqs=8, tokenizer=tok, speculative=spec)
    power = Path("/sys/class/power_supply/ADP0/online").read_text().strip()
    result = {"method": a.method, "k": a.k if spec else 0, "new_tokens": NEW, "reps": REPS, "ac_power": power,
              "kv_tokens": eng.cache.pool.num_blocks * eng.cache.block_size, "tasks": {}}
    for task, texts in prompts().items():
        per = []
        for text in texts:
            ids = tok.encode_chat([{"role": "user", "content": text}], enable_thinking=False)
            run_one(eng, ids)  # warmup (graphs, caches, clocks)
            runs = [run_one(eng, ids) for _ in range(REPS)]
            n, _, st = runs[0]
            tps = statistics.median((n - 1) / dt for n, dt, _ in runs)
            acc_len = st["emitted"] / st["steps"] if st.get("steps") else 1.0
            per.append({"tokens": n, "tok_s": tps, "accept_len": acc_len, "stats": st})
        result["tasks"][task] = {
            "tok_s": statistics.mean(p["tok_s"] for p in per),
            "accept_len": statistics.mean(p["accept_len"] for p in per),
            "prompts": per,
        }
        print(f"{a.method:6s} k={result['k']}  {task:9s}  {result['tasks'][task]['tok_s']:6.1f} tok/s  "
              f"accept len {result['tasks'][task]['accept_len']:.2f}", flush=True)
    result["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    out = ROOT / "benchmarks/results" / f"spec_{a.method}_k{result['k']}.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"peak {result['peak_gib']:.2f} GiB, KV room {result['kv_tokens']:,} tokens -> {out.name}")


if __name__ == "__main__":
    main()
