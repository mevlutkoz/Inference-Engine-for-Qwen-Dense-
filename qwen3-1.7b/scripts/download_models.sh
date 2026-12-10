#!/usr/bin/env bash
# Download the phase 0 model weights into models/ (git-ignored).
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
