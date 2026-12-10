"""Phase 0 demo: check the environment, then ask Qwen3 a question through HF transformers
and compare its decode speed with the bandwidth ceiling we measured.

Usage (from qwen3-1.7b/):
    uv run python scripts/demo_phase0.py
    uv run python scripts/demo_phase0.py --prompt "Türkiye'nin başkenti neresi?" --compiled
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import torch

# Known, harmless warnings (see docs/phase-0.md): FlashInfer's MoE kernels use names that
# nvidia-cutlass-dsl 4.9 deprecates, and Triton 3.9 announces a future default change.
# Order matters: importing cutlass installs its own "always show" filter for
# DSLDeprecationWarning, and the filter added LAST wins, so we add ours after the import.
from cutlass.base_dsl.common import DSLDeprecationWarning  # noqa: E402

warnings.filterwarnings("ignore", category=DSLDeprecationWarning)
warnings.filterwarnings("ignore", message=r".*TRITON_DEFAULT_FP_FUSION.*")

ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR))
sys.path.insert(0, str(ENGINE_DIR / "benchmarks"))
import qengine.cuda_env  # noqa: E402,F401  (CUDA_HOME -> venv CUDA 13.2, before flashinfer)
from ceiling import bytes_per_decode_token  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-1.7B")
    ap.add_argument("--prompt", default="Explain in two sentences what a GPU is.")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--compiled", action="store_true", help="static cache + torch.compile")
    args = ap.parse_args()

    # 1) Environment: the libraries we verified in phase 0.
    import flashinfer
    import transformers
    import triton
    print(f"GPU {torch.cuda.get_device_name(0)} sm_{''.join(map(str, torch.cuda.get_device_capability(0)))}"
          f" | torch {torch.__version__} | triton {triton.__version__}"
          f" | flashinfer {flashinfer.__version__} | transformers {transformers.__version__}")

    # 2) Load the model with HF (our baseline, not our engine yet).
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_dir = ENGINE_DIR / "models" / args.model
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()
    if args.compiled:
        model.generation_config.cache_implementation = "static"
        print("compiled mode: the first call compiles (~15 s)...")

    text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    inputs = tok(text, return_tensors="pt").to("cuda")
    gen = dict(do_sample=False, temperature=None, top_p=None, top_k=None)

    with torch.inference_mode():
        # Warmup (and compile) with the SAME max_new_tokens as the timed run: the static
        # cache is sized prompt + max_new_tokens, and a new size would trigger a recompile.
        model.generate(**inputs, max_new_tokens=args.max_new_tokens, **gen)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, **gen)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

    n_new = out.shape[1] - inputs["input_ids"].shape[1]
    print(f"\nQ: {args.prompt}\nA: {tok.decode(out[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True)}\n")

    # 3) Speed vs ceiling. This end-to-end number includes prefill, so it is a bit
    #    lower than the pure decode speed in benchmarks/hf_baseline.py.
    bw = json.loads((ENGINE_DIR / "benchmarks/results/bandwidth_balanced.json").read_text())["roofline_read_gbs"]
    ceiling = bw * 1e9 / bytes_per_decode_token(model_dir)["weights_per_token"]
    tps = n_new / dt
    print(f"{n_new} tokens in {dt:.2f} s = {tps:.1f} tok/s end-to-end "
          f"| ceiling ~{ceiling:.0f} tok/s (bandwidth {bw:.0f} GB/s) -> {tps / ceiling:.0%}")
    print(f"peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
