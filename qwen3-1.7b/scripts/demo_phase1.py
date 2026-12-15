"""Phase 1 demo: chat with OUR from-scratch Qwen3 (no KV cache), then optionally prove that
HF transformers produces exactly the same tokens.

Usage (from qwen3-1.7b/):
    uv run python scripts/demo_phase1.py
    uv run python scripts/demo_phase1.py --prompt "Türkiye'nin başkenti neresi?" --check-hf
    uv run python scripts/demo_phase1.py --thinking --max-new-tokens 120
"""

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore", message=r".*TRITON_DEFAULT_FP_FUSION.*")

ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR))
from qengine.engine.naive_generate import greedy_generate  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--prompt", default="Explain in two sentences what a GPU is.")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--thinking", action="store_true", help="let the model reason in <think> first")
    ap.add_argument("--check-hf", action="store_true", help="also run HF (no cache) and compare tokens")
    args = ap.parse_args()
    model_dir = ENGINE_DIR / "models" / args.model

    tok = Qwen3Tokenizer(model_dir)
    prompt_text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], enable_thinking=args.thinking)
    prompt_ids = tok.encode(prompt_text)
    print(f"prompt ({len(prompt_ids)} tokens):\n{prompt_text}")

    torch.cuda.reset_peak_memory_stats()
    model, rep = build_model(model_dir, "cuda", torch.bfloat16)
    print(f"loaded {rep.num_tensors} tensors ({rep.num_bytes_file / 1e9:.2f} GB) in {rep.seconds:.1f} s")

    greedy_generate(model, prompt_ids, 2, tok.eos_token_ids)  # warmup (CUDA/cuBLAS init)
    t0 = time.perf_counter()
    res = greedy_generate(model, prompt_ids, args.max_new_tokens, tok.eos_token_ids)
    total = time.perf_counter() - t0
    print("\n--- our engine (greedy, no KV cache) ---")
    print(tok.decode(res.tokens, skip_special_tokens=True))
    n = len(res.tokens)
    s = res.step_seconds
    print(f"\n{n} tokens in {total:.2f} s = {n / total:.1f} tok/s"
          f" (first step {1000 * s[0]:.1f} ms, last step {1000 * s[-1]:.1f} ms: every step recomputes"
          f" the whole sequence); stopped on EOS: {res.stopped_on_eos}")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
          f" | phase 0 reference: ceiling 107.6 tok/s, HF default 69.3 tok/s")

    if args.check_hf:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="eager")
        hf = hf.to("cuda").eval()
        out = hf.generate(
            torch.tensor([prompt_ids], device="cuda"), attention_mask=torch.ones(1, len(prompt_ids), dtype=torch.long, device="cuda"),
            max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
            use_cache=False, eos_token_id=sorted(tok.eos_token_ids), pad_token_id=151643,
        )
        hf_tokens = out[0, len(prompt_ids):].tolist()
        same = hf_tokens == res.tokens
        print(f"\nHF transformers (eager, no cache): {'IDENTICAL' if same else 'DIFFERENT'} tokens ({len(hf_tokens)} vs {n})")
        if not same:
            first = next((i for i, (a, b) in enumerate(zip(res.tokens, hf_tokens)) if a != b), min(n, len(hf_tokens)))
            print(f"first difference at step {first}; run tests/test_generate.py for the near-tie analysis")


if __name__ == "__main__":
    main()
