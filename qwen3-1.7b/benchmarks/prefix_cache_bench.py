"""TTFT with and without prefix caching for a shared ~1000-token document (phase 3, sub-step 4).
Writes benchmarks/results/prefix_cache.json.

    uv run python benchmarks/prefix_cache_bench.py

Each measured request = the same document + a NEW question (so only the document can come from
the cache). TTFT = time from add_request to the first generated token, one request at a time,
median of 7 after 3 warmups. Caching on: the document's blocks were filled by the warmup.
"""

from __future__ import annotations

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
from qengine.engine.request import SamplingParams  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402


def main():
    model_dir = ROOT / "models/Qwen3-1.7B"
    tok = Qwen3Tokenizer(model_dir)
    doc = tok.decode(tok.encode((ROOT / "CLAUDE.md").read_text())[:1000])
    prompt = lambda i: tok.encode_chat(  # noqa: E731
        [{"role": "user", "content": doc + f"\n\nQuestion {i}: what is item {i} of the roadmap?"}],
        enable_thinking=False)
    model, _ = build_model(model_dir, "cuda", torch.bfloat16, engine=EngineConfig())
    rows = {}
    for caching in (False, True):
        eng = LLMEngine(model, tok.eos_token_ids, num_blocks=600, enable_prefix_caching=caching)

        def ttft(i):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = eng.add_request(prompt(i), SamplingParams(max_new_tokens=1))
            while not r.output_ids:
                eng.step()
            return (time.perf_counter() - t0) * 1e3, r

        for i in range(3):
            ttft(i)
        hits0 = eng.scheduler.prefix_hit_tokens
        times, reqs = zip(*(ttft(100 + i) for i in range(7)))
        hit = (eng.scheduler.prefix_hit_tokens - hits0) / 7
        rows["on" if caching else "off"] = {"ttft_ms": statistics.median(times), "all_ms": list(times),
                                            "prompt_tokens": reqs[0].prompt_len, "hit_tokens_per_request": hit}
        print(f"prefix caching {'on ' if caching else 'off'}: TTFT {statistics.median(times):6.2f} ms "
              f"(prompt {reqs[0].prompt_len} tokens, {hit:.0f} from the cache)", flush=True)
        del eng
    speedup = rows["off"]["ttft_ms"] / rows["on"]["ttft_ms"]
    print(f"TTFT speedup {speedup:.1f}x")
    out = ROOT / "benchmarks/results/prefix_cache.json"
    out.write_text(json.dumps({"rows": rows, "speedup": speedup}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
