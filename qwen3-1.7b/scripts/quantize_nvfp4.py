"""Quantize a bf16 Qwen3 checkpoint to NVFP4 (ModelOpt format), offline (phase 6, sub-step 5).

    uv run python scripts/quantize_nvfp4.py models/Qwen3-1.7B models/Qwen3-1.7B-NVFP4
    uv run python scripts/quantize_nvfp4.py models/Qwen3-4B-Instruct-2507 models/Qwen3-4B-Instruct-2507-NVFP4

1. Calibration: the largest |input| of every decoder linear, HF transformers in bf16 on the CPU,
   over the first n_seq x seq_len tokens of WikiText-2's TRAIN split (the quality evaluation
   of sub-step 6 uses the TEST split: calibration and evaluation never share text).
2. Weights quantized on the GPU, one fused group at a time (qengine/quant/nvfp4_export.py), each
   16-value block's scale chosen by an activation-weighted error search (--scale-search act).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qengine.quant.nvfp4_export import calibrate, export_nvfp4, wikitext_sequences  # noqa: E402

WIKITEXT_TRAIN = ROOT / "models/datasets/wikitext/wikitext-2-raw-v1/train-00000-of-00001.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="bf16 checkpoint folder")
    ap.add_argument("dst", help="output folder (inside models/)")
    ap.add_argument("--n-seq", type=int, default=32, help="calibration sequences")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for the calibration forward")
    # Default "act", measured on 4 x 512 WikiText-2 test tokens vs bf16 (phase-6-plan change log):
    # PPL gap 1.7B +20.3% (RTN) -> +10.4% (act); 4B +11.2% -> +7.1%. Plain "mse" barely helped.
    ap.add_argument("--scale-search", choices=["none", "mse", "act"], default="act",
                    help="weight block scales: RTN (none), per-block MSE search, or activation-weighted search")
    a = ap.parse_args()

    t0 = time.perf_counter()
    seqs = wikitext_sequences(WIKITEXT_TRAIN, a.src, a.n_seq, a.seq_len)
    amax, sq = calibrate(a.src, seqs, a.threads)
    search = None if a.scale_search == "none" else a.scale_search
    t1 = time.perf_counter()
    print(f"calibration: {len(amax)} linears, {a.n_seq} x {a.seq_len} tokens, {t1 - t0:.0f} s", flush=True)
    calib = {"dataset": "Salesforce/wikitext wikitext-2-raw-v1 train (first rows joined)",
             "n_seq": a.n_seq, "seq_len": a.seq_len, "method": "max |input| per linear, HF bf16 on CPU",
             "weight_scale_search": search, "input_amax": amax}
    info = export_nvfp4(a.src, a.dst, amax, calib, scale_search=search, input_sq=sq)
    print(f"export: {info['tensors']} tensors, {info['bytes'] / 1e9:.3f} GB, {time.perf_counter() - t1:.0f} s -> {a.dst}")


if __name__ == "__main__":
    main()
