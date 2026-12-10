"""HF transformers baseline: the speed our engine has to beat.

Measures, for batch size 1 and greedy decoding:
  TTFT  time to first token = prefill of the whole prompt + the first generated token
  TPOT  time per output token during decode
  decode tok/s = 1000 / TPOT, and its % of the bandwidth ceiling (benchmarks/ceiling.py)
  peak VRAM (torch.cuda.max_memory_allocated)

How TTFT and TPOT are separated (generate() only gives a total):
  t1 = time of generate(max_new_tokens=1)     -> TTFT
  tN = time of generate(max_new_tokens=N)     -> TTFT + (N-1) decode steps
  TPOT = (tN - t1) / (N - 1)
min_new_tokens=N forces exactly N tokens (no early EOS), so every run does the same work.

Modes:
  default   bf16, SDPA attention, dynamic KV cache: what most people run
  compiled  static KV cache -> transformers auto-applies torch.compile to the forward

Usage (from qwen3-1.7b/):
  uv run python benchmarks/hf_baseline.py --mode default
  uv run python benchmarks/hf_baseline.py --mode compiled
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BENCH_DIR = Path(__file__).resolve().parent
ENGINE_DIR = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))
from ceiling import bytes_per_decode_token  # noqa: E402
from common import env_snapshot, median  # noqa: E402

PROMPT = "Explain in three sentences why the sky is blue."


def timed_generate(model, inputs, n_tokens: int) -> tuple[float, torch.Tensor]:
    """Wall-clock time of one greedy generate() call, in ms.

    Wall clock (not CUDA events) is right here: generate() mixes CPU work (Python loop,
    sampling logic, stopping checks) and GPU work, and the user waits for both.
    synchronize() before and after makes sure we time completed GPU work only.
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=n_tokens,
        min_new_tokens=n_tokens,
        do_sample=False,                 # greedy: deterministic, same work every run
        temperature=None, top_p=None, top_k=None,  # silence the sampling defaults of the repo
    )
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--mode", choices=["default", "compiled"], default="default")
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    assert args.reps >= 5, "project rule: at least 5 repetitions"

    model_dir = ENGINE_DIR / "models" / args.model
    env = env_snapshot()
    tok = AutoTokenizer.from_pretrained(model_dir)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    # Load on CPU, then move: device_map="cuda" would need the extra `accelerate` package.
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda").eval()
    load_s = time.perf_counter() - t0
    weights_mem = torch.cuda.memory_allocated()

    if args.mode == "compiled":
        # A static cache has a fixed shape, which lets torch.compile capture the decode step
        # (incl. CUDA graphs). transformers then compiles the forward automatically.
        model.generation_config.cache_implementation = "static"

    # Qwen3 chat template; thinking disabled so the answer is short and direct.
    text = tok.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tok(text, return_tensors="pt").to("cuda")
    prompt_len = inputs["input_ids"].shape[1]

    # 1) A normal answer to look at (stops at EOS).
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=args.new_tokens, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
    answer = tok.decode(out[0, prompt_len:], skip_special_tokens=True)

    # 2) Timing. Warmup first: CUDA context, cuBLAS heuristics, torch.compile (slow!).
    with torch.inference_mode():
        t_warm = time.perf_counter()
        for _ in range(3):
            timed_generate(model, inputs, 1)
            timed_generate(model, inputs, args.new_tokens)
        warmup_s = time.perf_counter() - t_warm
        torch.cuda.reset_peak_memory_stats()
        ttft = [timed_generate(model, inputs, 1)[0] for _ in range(args.reps)]
        total = [timed_generate(model, inputs, args.new_tokens)[0] for _ in range(args.reps)]
    peak_mem = torch.cuda.max_memory_allocated()

    ttft_ms = median(ttft)
    tpot_ms = (median(total) - ttft_ms) / (args.new_tokens - 1)
    decode_tps = 1e3 / tpot_ms

    # Ceiling at the AVERAGE context seen during decode (KV cache grows token by token).
    bw = json.loads((BENCH_DIR / "results/bandwidth_balanced.json").read_text())["roofline_read_gbs"] * 1e9
    b = bytes_per_decode_token(model_dir)
    avg_ctx = prompt_len + args.new_tokens / 2
    ceiling_tps = bw / (b["weights_per_token"] + avg_ctx * b["kv_per_context_token"])

    res = {
        "model": args.model, "mode": args.mode, "prompt_tokens": prompt_len,
        "new_tokens": args.new_tokens, "reps": args.reps,
        "load_s": load_s, "warmup_s": warmup_s,
        "ttft_ms": ttft_ms, "ttft_all_ms": ttft,
        "total_ms_all": total, "tpot_ms": tpot_ms, "decode_tok_s": decode_tps,
        "ceiling_tok_s": ceiling_tps, "pct_of_ceiling": decode_tps / ceiling_tps,
        "weights_mem_gb": weights_mem / 1e9, "peak_mem_gb": peak_mem / 1e9,
        "env": env, "answer": answer,
    }
    print(f"\nanswer ({args.model}, greedy):\n{answer}\n")
    print(f"mode={args.mode}  prompt={prompt_len} tok  new={args.new_tokens} tok  reps={args.reps} (median)")
    print(f"load {load_s:.1f} s | warmup {warmup_s:.1f} s")
    print(f"TTFT            {ttft_ms:8.2f} ms   (all: {', '.join(f'{x:.1f}' for x in ttft)})")
    print(f"TPOT            {tpot_ms:8.2f} ms")
    print(f"decode          {decode_tps:8.1f} tok/s  = {decode_tps / ceiling_tps:.1%} of ceiling "
          f"{ceiling_tps:.1f} tok/s (avg ctx {avg_ctx:.0f})")
    print(f"VRAM weights    {weights_mem / 1e9:8.2f} GB | peak {peak_mem / 1e9:.2f} GB")
    print(f"power profile {env['power_profile']}, GPU limit {env['gpu_power_limit_w']} W")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
