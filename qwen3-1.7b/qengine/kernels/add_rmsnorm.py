"""Fused residual-add + RMSNorm in Triton (phase 2, sub-step 5).

Why fuse: in eager PyTorch, `h = x + residual; y = rmsnorm(h) * w` is ~9 separate kernels
(add, cast, pow, mean, add eps, rsqrt, mul, cast, mul). Each one reads its input from GPU
memory and writes its output back, and each launch costs a few microseconds of fixed overhead.
For one decode token a row is only 2048 numbers (4 KB), so the launches dominate, not the math.
This kernel does all of it in ONE launch: the row is loaded into registers once, every
intermediate stays on-chip, and only the two results are written back.

    before:  x, residual ─> add ─> [h] ─> cast ─> pow ─> mean ─> ... ─> mul ─> y     (9 launches)
    after:   x, residual ─> [ one kernel: registers only ] ─> residual := h, x := y  (1 launch)

Numerics mirror HF Qwen3 op by op (see layers/rmsnorm.py), so results are bit-identical except
where the fp32 sum of squares is accumulated in a different order (at most 1 bf16 step):
    h   = bf16(x + residual)                   bf16 add, like the eager residual stream
    var = mean(fp32(h)^2)                      fp32
    y   = bf16( w * bf16(fp32(h) * rsqrt(var + eps)) )   cast BEFORE the weight multiply

In-place, like FlashInfer's and vLLM's fused_add_rmsnorm: residual is overwritten with h and
x with y. No new tensors, so nothing is allocated per call (helps the CUDA graph of sub-step 6).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    x_ptr, res_ptr, w_ptr, out_ptr,
    stride_x, stride_res, stride_out,
    n_cols, eps, inv_n,
    HAS_RESIDUAL: tl.constexpr,  # compile-time flag: Triton builds two specialized kernels
    BLOCK: tl.constexpr,         # power of two >= n_cols (2048 for Qwen3-1.7B)
):
    # One program (one thread block) per row = per token. A whole 2048-wide row fits in the
    # registers of one block, so the reduction (sum of squares) needs no second pass.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
        # Add in fp32, round once to the model dtype: exactly what torch does for a bf16 `+`.
        # The ROUNDED value is both the new residual and the norm's input, as in HF.
        h = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
        tl.store(res_ptr + row * stride_res + cols, h, mask=mask)
    else:
        h = x

    hf = h.to(tl.float32)
    # Masked-out columns were loaded as 0, so they add nothing to the sum; scale by the real
    # width, not by BLOCK. torch's mean() multiplies by a fp32 1/N (a Triton `/` would be an
    # approximate division).
    var = tl.sum(hf * hf, axis=0) * inv_n
    normed = (hf * tl.rsqrt(var + eps)).to(x.dtype)  # cast first ...
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    y = (w.to(tl.float32) * normed.to(tl.float32)).to(x.dtype)  # ... then the weight (HF order)
    tl.store(out_ptr + row * stride_out + cols, y, mask=mask)


def _launch(x, residual, weight, eps, out):
    assert x.dim() == 2 and x.stride(-1) == 1 and out.stride(-1) == 1, "rows must be contiguous"
    assert weight.shape == (x.shape[1],) and weight.is_contiguous()
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)
    # 2048 elements / (8 warps x 32 threads) = 8 elements per thread: one 16-byte vector load
    # of bf16 each. Fewer warps for narrow rows (e.g. 128-wide QK-Norm rows).
    num_warps = 8 if block >= 2048 else 4 if block >= 512 else 1
    _add_rmsnorm_kernel[(n_rows,)](
        x, residual if residual is not None else x, weight, out,
        x.stride(0), residual.stride(0) if residual is not None else 0, out.stride(0),
        n_cols, eps, 1.0 / n_cols,
        HAS_RESIDUAL=residual is not None, BLOCK=block, num_warps=num_warps,
        enable_fp_fusion=False,  # no FMA: torch squares and sums in separate, rounded steps
    )


def fused_add_rmsnorm_(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    """In place: residual := x + residual;  x := rmsnorm(residual) * weight.   x, residual: [T, N]."""
    assert residual.shape == x.shape and residual.stride(-1) == 1
    _launch(x, residual, weight, eps, out=x)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Out of place, no residual (first layer: the embedding output must stay as the residual)."""
    out = torch.empty_like(x)
    _launch(x, None, weight, eps, out)
    return out
