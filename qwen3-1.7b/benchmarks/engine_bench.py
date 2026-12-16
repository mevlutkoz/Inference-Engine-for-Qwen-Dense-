"""Our engine's batch-size-1 speed, same protocol as benchmarks/hf_baseline.py.

  TTFT  = median wall time of generating 1 token  (prefill + first token)
  total = median wall time of generating N tokens (EOS ignored: same work every run)
  TPOT  = (total - TTFT) / (N - 1);  decode tok/s = 1000 / TPOT
  3 warmups of both, 5 timed reps each, median. Ceiling at the average decode context.

Usage (from qwen3-1.7b/):
  uv run python benchmarks/engine_bench.py --label kv_cache
  uv run python benchmarks/engine_bench.py --label kv_cache --long     # ~1000-token prompt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from ceiling import bytes_per_decode_token  # noqa: E402
from common import env_snapshot, median  # noqa: E402

from qengine.cache.kv_cache import KVCache  # noqa: E402
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.generate import generate  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402

PROMPT = "Explain in three sentences why the sky is blue."  # same as the HF baseline


def timed(fn) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--label", required=True, help="sub-step name, used in the output file")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--long", action="store_true", help="~1000-token prompt (project CLAUDE.md)")
    ap.add_argument("--disable", nargs="*", default=[], help="EngineConfig flags to turn off (A/B tests)")
    ap.add_argument("--attention", default=None, help="override EngineConfig.attention_backend")
    ap.add_argument("--norm", default=None, help="override EngineConfig.norm_backend")
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE",
                    help="override any string EngineConfig field, e.g. --set act_backend=torch")
    args = ap.parse_args()
    assert args.reps >= 5

    model_dir = ROOT / "models" / args.model
    tok = Qwen3Tokenizer(model_dir)
    content = PROMPT
    if args.long:
        doc = tok.decode(tok.encode((ROOT / "CLAUDE.md").read_text())[:950])
        content = doc + "\n\nSummarize the text above in three sentences."
    prompt = tok.encode_chat([{"role": "user", "content": content}], enable_thinking=False)

    model, _ = build_model(model_dir, "cuda", torch.bfloat16, engine=EngineConfig(
        **{f: False for f in args.disable}, **({"attention_backend": args.attention} if args.attention else {}),
        **({"norm_backend": args.norm} if args.norm else {}),
        **dict(kv.split("=", 1) for kv in args.set)))
    print(f"engine: {model.engine}")
    cache = KVCache(model.cfg, args.max_len, "cuda", torch.bfloat16)
    run = lambda n: generate(model, cache, prompt, n, tok.eos_token_ids, ignore_eos=True)  # noqa: E731

    for _ in range(3):
        run(1)
        run(args.new_tokens)
    torch.cuda.reset_peak_memory_stats()
    ttft = [timed(lambda: run(1)) for _ in range(args.reps)]
    total = [timed(lambda: run(args.new_tokens)) for _ in range(args.reps)]
    peak = torch.cuda.max_memory_allocated()

    ttft_ms = median(ttft)
    tpot_ms = (median(total) - ttft_ms) / (args.new_tokens - 1)
    tps = 1e3 / tpot_ms
    bw = json.loads((ROOT / "benchmarks/results/bandwidth_balanced.json").read_text())["roofline_read_gbs"] * 1e9
    b = bytes_per_decode_token(model_dir)
    avg_ctx = len(prompt) + args.new_tokens / 2
    ceiling = bw / (b["weights_per_token"] + avg_ctx * b["kv_per_context_token"])
    answer = tok.decode(run(40).tokens, skip_special_tokens=True)

    res = {
        "label": args.label, "model": args.model, "prompt_tokens": len(prompt), "new_tokens": args.new_tokens,
        "reps": args.reps, "ttft_ms": ttft_ms, "ttft_all_ms": ttft, "total_all_ms": total,
        "tpot_ms": tpot_ms, "decode_tok_s": tps, "ceiling_tok_s": ceiling, "pct_of_ceiling": tps / ceiling,
        "peak_vram_bytes": peak, "kv_cache_bytes": cache.nbytes, "answer_first_40": answer, "env": env_snapshot(),
    }
    suffix = "_long" if args.long else ""
    out = ROOT / f"benchmarks/results/engine_{args.label}{suffix}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[{args.label}] prompt={len(prompt)} tok new={args.new_tokens} reps={args.reps} (median)")
    print(f"TTFT   {ttft_ms:8.2f} ms   (all: {', '.join(f'{x:.1f}' for x in ttft)})")
    print(f"TPOT   {tpot_ms:8.2f} ms")
    print(f"decode {tps:8.1f} tok/s = {tps / ceiling:.1%} of ceiling {ceiling:.1f} tok/s (avg ctx {avg_ctx:.0f})")
    print(f"peak VRAM {peak / 2**30:.2f} GiB (KV cache {cache.nbytes / 2**20:.0f} MiB)")
    print(f"answer: {answer!r}")
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
