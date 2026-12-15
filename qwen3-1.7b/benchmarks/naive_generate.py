"""Speed of the phase 1 cache-less greedy loop on Qwen3-1.7B (bs=1).

One generation step = one full forward over the whole context (no KV cache). We time a single
step at several context lengths: warmup 3, 7 timed repetitions with CUDA events, median.

Usage: uv run python benchmarks/naive_generate.py
"""

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
from common import env_snapshot, gpu_time_ms, median  # noqa: E402

from qengine.model.qwen3 import build_model  # noqa: E402

CEILING_TOK_S = 107.6  # phase 0, context 0
LENGTHS = [1, 20, 100, 500, 1000, 2000]


def main() -> None:
    torch.cuda.reset_peak_memory_stats()
    model, rep = build_model(ROOT / "models/Qwen3-1.7B", "cuda", torch.bfloat16)
    rows = []
    for L in LENGTHS:
        ids = torch.randint(0, 151643, (L,), device="cuda", generator=torch.Generator("cuda").manual_seed(L))
        with torch.no_grad():
            times = gpu_time_ms(lambda: model(ids, last_only=True), warmup=3, reps=7)
        ms = median(times)
        rows.append({"context": L, "step_ms_median": ms, "tok_s": 1000 / ms,
                     "pct_of_ceiling": 100 * (1000 / ms) / CEILING_TOK_S})
        print(f"context {L:>5}: {ms:8.2f} ms/step  {1000 / ms:7.2f} tok/s  "
              f"({100 * (1000 / ms) / CEILING_TOK_S:5.1f}% of the 107.6 tok/s ceiling)")
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"peak VRAM {peak:.2f} GiB")
    out = {"rows": rows, "peak_vram_gib": peak, "env": env_snapshot()}
    path = ROOT / "benchmarks/results/naive_generate.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
