"""Phase 7 demo: the same greedy answer, faster, with each speculative method.

    uv run python scripts/demo_phase7.py            # a code-edit prompt
    uv run python scripts/demo_phase7.py --chat     # an open question

Prints, for no speculation and for n-gram / EAGLE-3 / draft model: decode tok/s, tokens per
target forward (acceptance length) and whether the text equals the non-speculative text.
(Equality is expected but not guaranteed outside batch-invariant mode: the verification pass
runs the decode kernels with more rows, which can flip a near-tie; the tests check exact
equality in batch-invariant mode.)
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
from qengine.spec_decode.decoder import SpecConfig  # noqa: E402
from qengine.tokenizer.tokenizer import Qwen3Tokenizer  # noqa: E402

M = ROOT / "models"
CODE = ("Rewrite this Python function with type hints and a docstring; keep everything else the same:\n\n"
        "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
        "            out.append(b[j]); j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n")
CHAT = "Explain in a few paragraphs why the sky is blue."
CONFIGS = {
    "none": None,
    "ngram k=4": lambda: SpecConfig("ngram", 4),
    "eagle3 k=3": lambda: SpecConfig("eagle3", 3, draft_dir=str(M / "Qwen3-1.7B_eagle3")),
    "draft (0.6B) k=2": lambda: SpecConfig("draft", 2, draft_dir=str(M / "Qwen3-0.6B")),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chat", action="store_true")
    a = ap.parse_args()
    tok = Qwen3Tokenizer(M / "Qwen3-1.7B")
    model, _ = build_model(M / "Qwen3-1.7B", "cuda", torch.bfloat16, engine=EngineConfig())
    ids = tok.encode_chat([{"role": "user", "content": CHAT if a.chat else CODE}], enable_thinking=False)
    ref_text = None
    for name, make in CONFIGS.items():
        eng = LLMEngine(model, tok.eos_token_ids, max_num_seqs=8, tokenizer=tok,
                        speculative=make() if make else None)
        eng.generate([ids], SamplingParams(max_new_tokens=16))  # warmup
        if eng.spec:
            eng.spec.stats = {k: 0 for k in eng.spec.stats}
        req = eng.add_request(ids, SamplingParams(max_new_tokens=300))
        eng.step()  # prefill + first token
        torch.cuda.synchronize()
        t = time.perf_counter()
        while eng.has_unfinished():
            eng.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        n = len(req.output_ids)
        st = eng.spec.stats if eng.spec else None
        acc = st["emitted"] / st["steps"] if st and st["steps"] else 1.0
        if ref_text is None:
            ref_text = req.text
            print(req.text.strip(), "\n")
        print(f"{name:18s} {(n - 1) / dt:6.1f} tok/s   {acc:.2f} tokens per target forward   "
              f"same text as 'none': {req.text == ref_text}   KV room "
              f"{eng.cache.pool.num_blocks * eng.cache.block_size:,} tokens")
        del eng
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
