#!/usr/bin/env bash
# Download the model weights and datasets into models/ (git-ignored).
#
# Each model is pinned to an exact Hugging Face commit, so every test and benchmark in
# this project always runs on the same weights, even if Qwen updates the repo later.
# Re-running is safe: files that are already complete are skipped.
#
# Usage (from qwen3-1.7b/):  bash scripts/download_models.sh
set -euo pipefail
cd "$(dirname "$0")/.."

HF=.venv/bin/hf

download() {
    local repo=$1 revision=$2 dest=$3
    echo "==> $repo @ ${revision:0:10} -> $dest"
    "$HF" download "$repo" --revision "$revision" --local-dir "$dest"
}

# Development / test model (~1.5 GB): fast to load, same tokenizer as 1.7B.
download Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca models/Qwen3-0.6B
# Main model (~4.1 GB).
download Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e models/Qwen3-1.7B

# ---------------------------------------------------------------- phase 6 (quantization)
# Hugging Face's own cache and Xet chunk store also stay inside models/ (nothing in ~/.cache).
export HF_HOME=models/.hf-home HF_XET_CACHE=models/.hf-home/xet

# Qwen's official FP8 checkpoints (block-wise E4M3 weights, 128x128 scales).
download Qwen/Qwen3-1.7B-FP8 1641e6c1b620b7ed7e8711b443990429a23b1b99 models/Qwen3-1.7B-FP8
download Qwen/Qwen3-4B-Instruct-2507-FP8 8591804019c8b22094c3b5b4454e0edc05dffc98 models/Qwen3-4B-Instruct-2507-FP8
# bf16 4B (8 GB, disk only): the NVFP4 source and the quality reference (runs on the CPU).
download Qwen/Qwen3-4B-Instruct-2507 cdbee75f17c01a7cc42f958dc650907174af0554 models/Qwen3-4B-Instruct-2507

# Datasets: NVFP4 calibration (WikiText-2 train), quality evaluation (WikiText-2 test, GSM8K test).
"$HF" download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
    --include "wikitext-2-raw-v1/*" --local-dir models/datasets/wikitext
"$HF" download openai/gsm8k --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866 \
    --include "main/*" --local-dir models/datasets/gsm8k

# Our NVFP4 checkpoints are built, not downloaded (about 1 min each):
#   .venv/bin/python scripts/quantize_nvfp4.py models/Qwen3-1.7B models/Qwen3-1.7B-NVFP4
#   .venv/bin/python scripts/quantize_nvfp4.py models/Qwen3-4B-Instruct-2507 models/Qwen3-4B-Instruct-2507-NVFP4
#   (--scale-search none writes the plain RTN variant, models/*-NVFP4-rtn)

# ---------------------------------------------------------------- phase 7 (speculative decoding)
# EAGLE-3 head for Qwen3-1.7B (Tencent AngelSlim, 262 MB; .bin read with weights_only=True).
# The draft-model method uses models/Qwen3-0.6B (above).
download AngelSlim/Qwen3-1.7B_eagle3 94441b48acc5804677ae12259617c83323b543a9 models/Qwen3-1.7B_eagle3
