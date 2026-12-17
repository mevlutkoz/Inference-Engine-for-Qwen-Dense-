"""Phase 2 demo: chat with the FAST engine path (KV cache, fused weights, FlashInfer attention,
our Triton kernels, CUDA graph decode), stream the answer, then measure decode speed with and
without the CUDA graph and compare it with the ceiling from phase 0.

Usage (from qwen3-1.7b/):
    uv run python scripts/demo_phase2.py
    uv run python scripts/demo_phase2.py --prompt "Türkiye'nin başkenti neresi? İki cümleyle anlat."
    uv run python scripts/demo_phase2.py --thinking --max-new-tokens 400
    uv run python scripts/demo_phase2.py --no-speed       # only the chat answer

Plug the laptop in first: on battery the GPU clocks down and decode is ~40% slower.
"""

import argparse
import dataclasses
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore", message=r".*TRITON_DEFAULT_FP_FUSION.*")

ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR))
sys.path.insert(0, str(ENGINE_DIR / "benchmarks"))
from ceiling import bytes_per_decode_token  # noqa: E402

from qengine.cache.kv_cache import KVCache  # noqa: E402
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.generate import generate  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402


class Streamer:
    """Prints text as tokens arrive. Decodes the whole answer each time and prints the new tail;
    holds back a tail that ends in an incomplete UTF-8 character (shown as U+FFFD), which
    happens when one Turkish letter is split over two tokens. (Phase 4 does this properly.)"""

    def __init__(self, tok):
        self.tok, self.ids, self.printed = tok, [], 0

    def __call__(self, token_id: int) -> None:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("�"):
            return
        print(text[self.printed:], end="", flush=True)
        self.printed = len(text)


def decode_speed(model, cache, prompt_ids, n_tokens, reps):
    """Median TPOT (ms) of `reps` runs of n_tokens (EOS ignored), plus the tokens of the last run."""
    tpots, res = [], None
    for _ in range(reps):
        res = generate(model, cache, prompt_ids, n_tokens, set(), ignore_eos=True)
        tpots.append(1e3 * statistics.median(res.step_seconds[1:]))  # step 0 = prefill (TTFT)
    return statistics.median(tpots), res.tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Explain in three sentences why LLM decoding is limited by memory bandwidth.")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--thinking", action="store_true", help="let the model reason in <think> first")
    ap.add_argument("--no-speed", action="store_true", help="skip the graph vs eager speed comparison")
    args = ap.parse_args()
    model_dir = ENGINE_DIR / "models" / "Qwen3-1.7B"

    tok = Qwen3Tokenizer(model_dir)
    prompt_text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], enable_thinking=args.thinking)
    prompt_ids = tok.encode(prompt_text)

    torch.cuda.reset_peak_memory_stats()
    engine = EngineConfig()  # every phase 2 optimization on (the defaults)
    model, rep = build_model(model_dir, "cuda", torch.bfloat16, engine=engine)
    cache = KVCache(model.cfg, 4096, "cuda", torch.bfloat16)  # 4096 positions x 112 KiB = 448 MiB
    print(f"loaded {rep.num_bytes_file / 1e9:.2f} GB in {rep.seconds:.1f} s; engine: {engine}")
    print("warming up (first run compiles Triton/FlashInfer kernels and captures the CUDA graph) ...")
    generate(model, cache, prompt_ids, 8, set(), ignore_eos=True)

    print(f"\nuser ({len(prompt_ids)} prompt tokens): {args.prompt}\nassistant: ", end="", flush=True)
    t0 = time.perf_counter()
    res = generate(model, cache, prompt_ids, args.max_new_tokens, tok.eos_token_ids, on_token=Streamer(tok))
    wall = time.perf_counter() - t0
    n = len(res.tokens)
    print(f"\n\n{n} tokens in {wall:.2f} s (incl. printing); TTFT {1e3 * res.step_seconds[0]:.1f} ms, "
          f"decode median {1e3 * statistics.median(res.step_seconds[1:]):.2f} ms/token; "
          f"stopped on EOS: {res.stopped_on_eos}")

    if not args.no_speed:
        n_tok, reps = 128, 5
        print(f"\nspeed: {n_tok} tokens, EOS ignored, median of {reps} runs")
        tpot_graph, toks_graph = decode_speed(model, cache, prompt_ids, n_tok, reps)
        # Same weights and kernels, only the decode step is launched kernel by kernel. The
        # cuda_graph flag is only read by generate(), so swapping the config is enough here.
        model.engine = dataclasses.replace(engine, cuda_graph=False)
        generate(model, cache, prompt_ids, 4, set(), ignore_eos=True)  # warm up the eager path
        tpot_eager, toks_eager = decode_speed(model, cache, prompt_ids, n_tok, reps)
        model.engine = engine

        bw = json.loads((ENGINE_DIR / "benchmarks/results/bandwidth_balanced.json").read_text())["roofline_read_gbs"] * 1e9
        b = bytes_per_decode_token(model_dir)
        ceiling = bw / (b["weights_per_token"] + (len(prompt_ids) + n_tok / 2) * b["kv_per_context_token"])
        print("| decode mode | TPOT | tok/s | % of ceiling |")
        print("|---|---|---|---|")
        for name, t in (("CUDA graph (default)", tpot_graph), ("eager launches", tpot_eager)):
            print(f"| {name} | {t:.2f} ms | {1e3 / t:.1f} | {1e3 / t / ceiling:.1%} |")
        print(f"ceiling {ceiling:.1f} tok/s ({b['weights_per_token'] / 1e9:.2f} GB read per token at "
              f"{bw / 1e9:.0f} GB/s) | phase 0: HF eager 69.3, HF + torch.compile 91.9 tok/s")
        print(f"graph and eager produced {'IDENTICAL' if toks_graph == toks_eager else 'DIFFERENT'} tokens "
              f"(expected identical below ~500 context positions, where FlashInfer does not split the KV)")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
