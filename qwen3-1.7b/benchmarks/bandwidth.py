"""Measure the real GPU memory bandwidth (GB/s): the roofline reference of the project.

Three methods, because they answer different questions:
  copy        dst.copy_(src)        reads N bytes AND writes N bytes  -> counts 2N
  torch_read  src.sum()             reads N bytes, writes ~nothing    -> counts N
  triton_read our own read kernel   reads N bytes, writes N/BLOCK     -> counts N

Batch-size-1 decode only *reads* weights, so the best read-only number is the roofline.

Usage (from qwen3-1.7b/):  uv run python benchmarks/bandwidth.py
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import env_snapshot, gpu_time_ms, median, theoretical_bandwidth_gbs  # noqa: E402

GB = 1e9  # decimal GB, the unit GPU datasheets use for bandwidth


@triton.jit
def _read_kernel(x_ptr, partial_ptr, n_elements, BLOCK: tl.constexpr):
    # Each program reads BLOCK consecutive elements and writes ONE partial sum.
    # Writing the sum is what forces the loads to really happen: a kernel that loads
    # data and throws it away can be optimized into a kernel that does nothing.
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets, mask=offsets < n_elements, other=0.0)
    tl.store(partial_ptr + pid, tl.sum(x, axis=0))


def triton_read(x: torch.Tensor, partial: torch.Tensor, block: int) -> torch.Tensor:
    grid = (triton.cdiv(x.numel(), block),)
    _read_kernel[grid](x, partial, x.numel(), BLOCK=block, num_warps=8)
    return partial


def measure(size_bytes: int, reps: int) -> dict:
    n = size_bytes // 4                                   # fp32 elements
    src = torch.randn(n, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    block = 8192
    partial = torch.empty(triton.cdiv(n, block), device="cuda", dtype=torch.float32)

    # Correctness first: our read kernel must compute a real sum, or it measures nothing.
    torch.testing.assert_close(triton_read(src, partial, block).sum(), src.sum(),
                               rtol=1e-3, atol=1e-1)

    methods = {
        "copy":        (lambda: dst.copy_(src),                  2 * size_bytes),
        "torch_read":  (lambda: src.sum(),                       size_bytes),
        "triton_read": (lambda: triton_read(src, partial, block), size_bytes),
    }
    row = {"size_mb": size_bytes / 2**20}
    for name, (fn, moved_bytes) in methods.items():
        times = gpu_time_ms(fn, warmup=3, reps=reps)
        row[name] = {
            "median_ms": median(times),
            "gbs": moved_bytes / GB / (median(times) / 1e3),
            "min_ms": min(times),
            "max_ms": max(times),
        }
    del src, dst, partial
    torch.cuda.empty_cache()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", type=Path, default=None, help="write results as JSON")
    args = ap.parse_args()

    env = env_snapshot()
    peak = theoretical_bandwidth_gbs()
    print(json.dumps(env, indent=2))
    print(f"theoretical peak: {peak:.1f} GB/s  |  reps={args.reps}, median reported\n")

    sizes = [256 * 2**20, 512 * 2**20, 1024 * 2**20, 2048 * 2**20]
    rows = [measure(s, args.reps) for s in sizes]

    methods = ["copy", "torch_read", "triton_read"]
    print(f"{'size':>8} | " + " | ".join(f"{m:>18}" for m in methods))
    for r in rows:
        cells = [f"{r[m]['gbs']:6.1f} GB/s ({r[m]['gbs'] / peak:5.1%})" for m in methods]
        print(f"{r['size_mb']:6.0f}MB | " + " | ".join(f"{c:>18}" for c in cells))

    best_read = max(max(r["torch_read"]["gbs"], r["triton_read"]["gbs"]) for r in rows)
    print(f"\nroofline (best read-only median): {best_read:.1f} GB/s = {best_read / peak:.1%} of peak")
    # Recorded at the very end: did the GPU heat up / clock down during the run?
    env_after = env_snapshot()
    print(f"after run: temp {env_after['gpu_temp_c']} C, sm {env_after['sm_clock_mhz']} MHz, "
          f"mem {env_after['mem_clock_mhz']} MHz")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"env": env, "env_after": env_after,
                                        "theoretical_peak_gbs": peak, "rows": rows,
                                        "roofline_read_gbs": best_read}, indent=2))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
