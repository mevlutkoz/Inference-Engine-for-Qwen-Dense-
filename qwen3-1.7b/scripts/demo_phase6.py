"""Phase 6 demo: Qwen3-4B-Instruct-2507 (8 GB in bf16, does not fit the 8 GB GPU) in FP8 and NVFP4.

    uv run python scripts/demo_phase6.py                    (FP8 and NVFP4, bf16 KV cache)
    uv run python scripts/demo_phase6.py --kv-cache-dtype fp8

For each format, one after the other (both do not fit at once): build the model, ask the same
question, print the answer, the single-request decode speed, the weight memory and how many
tokens of KV cache fit.
"""

from __future__ import annotations

import argparse
import gc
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
from qengine.tokenizer.tokenizer import Qwen3Tokenizer  # noqa: E402

QUESTION = "Bir trende 3 vagon var, her vagonda 42 yolcu. 17 kişi iniyor. Kaç yolcu kaldı? Kısaca açıkla."
MODELS = ["Qwen3-4B-Instruct-2507-FP8", "Qwen3-4B-Instruct-2507-NVFP4"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv-cache-dtype", choices=["auto", "fp8"], default="auto")
    a = ap.parse_args()
    for name in MODELS:
        d = ROOT / "models" / name
        if not d.exists():
            print(f"{name}: missing (scripts/download_models.sh, scripts/quantize_nvfp4.py)")
            continue
        tok = Qwen3Tokenizer(d)
        model, rep = build_model(d, "cuda", torch.bfloat16, engine=EngineConfig())
        weights = torch.cuda.memory_allocated() / 2**30
        eng = LLMEngine(model, tok.eos_token_ids, max_num_seqs=8, tokenizer=tok,
                        kv_cache_dtype=torch.float8_e4m3fn if a.kv_cache_dtype == "fp8" else None)
        prompt = tok.encode_chat([{"role": "user", "content": QUESTION}])
        eng.generate([prompt], SamplingParams(max_new_tokens=16))           # warmup
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = eng.generate([prompt], SamplingParams(max_new_tokens=200))[0]
        torch.cuda.synchronize()
        secs = time.perf_counter() - t
        n = len(r.output_ids)
        print(f"\n=== {name}  (KV cache: {'fp8' if a.kv_cache_dtype == 'fp8' else 'bf16'})")
        print(tok.decode(r.output_ids, skip_special_tokens=True).strip())
        print(f"--> {n} tokens in {secs:.2f} s = {n / secs:.1f} tok/s (incl. prefill) | weights {weights:.2f} GiB | "
              f"KV room {eng.cache.pool.num_blocks * eng.cache.block_size:,} tokens | "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        del eng, model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
