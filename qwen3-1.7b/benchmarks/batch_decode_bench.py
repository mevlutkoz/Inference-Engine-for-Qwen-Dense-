"""Batched decode through the ModelRunner: step time and throughput at several batch sizes
(phase 3). Writes benchmarks/results/batch_decode_<label>.json.

    uv run python benchmarks/batch_decode_bench.py --label eager_runner

B copies of the 29-token chat prompt start together (no prefix caching yet, so each copy is
prefilled), then decode 128 tokens each (EOS ignored). Decode step time = (time of 129 tokens -
time of 1 token) / 128, median of 5 runs after 2 warmups. Throughput = B / step time.
Ceiling: B / ((weights + B x avg ctx x 112 KiB) / measured bandwidth).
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
sys.path.insert(0, str(ROOT / "benchmarks"))
from ceiling import bytes_per_decode_token  # noqa: E402

from qengine.cache.paged_kv_cache import PagedKVCache  # noqa: E402
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.batch_generate import generate_batch  # noqa: E402
from qengine.engine.model_runner import ModelRunner  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--batch-sizes", default="1,4,16,64")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--eager", action="store_true", help="no CUDA graphs (A/B)")
    ap.add_argument("--batch-invariant", action="store_true", help="EngineConfig(batch_invariant=True)")
    args = ap.parse_args()
    model_dir = ROOT / "models/Qwen3-1.7B"
    tok = Qwen3Tokenizer(model_dir)
    prompt = tok.encode_chat([{"role": "user", "content": "Türkiye'nin başkenti neresidir? Kısaca açıkla."}],
                             enable_thinking=False)
    model, _ = build_model(model_dir, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=args.batch_invariant))
    sizes = [int(x) for x in args.batch_sizes.split(",")]
    per_seq_blocks = -(-(len(prompt) + args.new_tokens + 1) // 16)
    cache = PagedKVCache(model.cfg, max(sizes) * per_seq_blocks + 1, "cuda", torch.bfloat16)
    runner = ModelRunner(model, cache, cuda_graph=not args.eager)
    bw = json.loads((ROOT / "benchmarks/results/bandwidth_balanced.json").read_text())["roofline_read_gbs"] * 1e9
    b = bytes_per_decode_token(model_dir)
    avg_ctx = len(prompt) + args.new_tokens / 2

    def timed(n, B):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        generate_batch(runner, [prompt] * B, n, ignore_eos=True)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    rows = []
    for B in sizes:
        for _ in range(2):
            timed(args.new_tokens + 1, B)
        t1 = statistics.median(timed(1, B) for _ in range(5))
        tn = statistics.median(timed(args.new_tokens + 1, B) for _ in range(5))
        step = (tn - t1) / args.new_tokens
        ceiling = B / ((b["weights_per_token"] + B * avg_ctx * b["kv_per_context_token"]) / bw)
        r = {"batch": B, "step_ms": step * 1e3, "tok_s": B / step, "ceiling_tok_s": ceiling,
             "pct_of_ceiling": B / step / ceiling, "prefill_ms": t1 * 1e3}
        rows.append(r)
        print(f"B={B:<3} step {r['step_ms']:6.2f} ms  {r['tok_s']:7.1f} tok/s  "
              f"= {r['pct_of_ceiling']:.1%} of ceiling {ceiling:7.1f}  (prefill+1st token {r['prefill_ms']:.1f} ms)",
              flush=True)
    out = ROOT / f"benchmarks/results/batch_decode_{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "prompt_tokens": len(prompt), "new_tokens": args.new_tokens,
                               "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, "rows": rows}, indent=1))
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; wrote {out}")


if __name__ == "__main__":
    main()
