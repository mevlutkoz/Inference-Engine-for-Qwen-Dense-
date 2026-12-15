"""Compare our Qwen3 with HF transformers layer by layer.

Usage:
    uv run python scripts/compare_layers.py --model models/Qwen3-0.6B --dtype fp32
    uv run python scripts/compare_layers.py --model models/Qwen3-1.7B --dtype bf16 --tokens 1000
"""

import argparse
import contextlib
import sys
import warnings
from pathlib import Path

import torch

# Scripts run from anywhere: make the engine root importable (same approach as phase 0 scripts).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qengine.model.compare import diff_rows, format_rows, run_hf, run_ours, strict_fp32  # noqa: E402

warnings.filterwarnings("ignore", message=".*TRITON_DEFAULT_FP_FUSION.*")

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--dtype", choices=DTYPES, default="fp32")
    ap.add_argument("--tokens", type=int, default=20, help="number of random prompt token ids")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dtype = DTYPES[args.dtype]
    g = torch.Generator().manual_seed(args.seed)
    # Random ids below 151643: ordinary vocabulary tokens, no special tokens.
    ids = torch.randint(0, 151643, (args.tokens,), generator=g)

    ctx = strict_fp32() if dtype == torch.float32 else contextlib.nullcontext()
    with ctx:
        (ours,), peak_ours = run_ours(args.model, [ids], dtype)
        (hf,), peak_hf = run_hf(args.model, [ids], dtype)

    print(f"model={args.model} dtype={args.dtype} tokens={args.tokens}")
    print(format_rows(diff_rows(ours, hf)))
    am, bm = ours["lm_head"].argmax(-1), hf["lm_head"].argmax(-1)
    print(f"argmax equal at {(am == bm).sum().item()}/{len(am)} positions")
    print(f"peak VRAM: ours {peak_ours / 2**30:.2f} GiB, HF {peak_hf / 2**30:.2f} GiB (run one after another)")


if __name__ == "__main__":
    main()
