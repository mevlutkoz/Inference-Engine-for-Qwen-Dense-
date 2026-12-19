"""Temperature softmax with an optional min-p cut, in one kernel (phase 4, sub-step 7).

    probs[r, i] = exp((x_i - m) / T_r) / Z_r       for tokens with p_i >= min_p_r * p_max
                  0                                otherwise
    (Z_r renormalizes over the kept tokens; m = max_i x_i, p_max = exp(0) / S = 1 / S)

What it replaces on the full-vocabulary sampling path: an fp32 copy of the logits, x / T, and
torch.softmax: three kernels that each read and write the whole [R, V] matrix (146 + 244 +
~360 µs at R = 64, measured), plus a torch min-p mask. Here each program reads its row (bf16 or
fp32) and writes the fp32 probabilities once:

    pass 1  running max m and S = sum exp((x_i - m) / T), online (rescaled when m grows)
    pass 2  only when min_p > 0: K = sum of the kept terms (p_i >= min_p / S)
    pass 3  write exp((x_i - m) / T) / K   (K = S without min-p)

The input is read 2 or 3 times (300 KB per bf16 row, mostly from L2), the output written once.
The blocks are visited in a fixed order by one program per row, so a row's probabilities do
not depend on the rest of the batch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 4096


@triton.jit
def _temp_softmax_kernel(x_ptr, stride_x, out_ptr, stride_o, t_ptr, minp_ptr, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    o_row = out_ptr + row.to(tl.int64) * stride_o
    t = tl.load(t_ptr + row)
    min_p = tl.load(minp_ptr + row)
    m = float("-inf")
    s = 0.0
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        z = tl.load(x_row + offs, mask=offs < V, other=float("-inf")).to(tl.float32) / t
        m_new = tl.maximum(m, tl.max(z, axis=0))
        # A block that is all -inf (masked tokens) leaves m_new = -inf, and exp(-inf - -inf) is
        # NaN: shift by 0 instead. The terms are exp(-inf) = 0 either way.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        s = s * tl.exp(m - m_safe) + tl.sum(tl.exp(z - m_safe), axis=0)
        m = m_new
    # m is the max of x / T here, so the largest term is exp(0) = 1 and p_max = 1 / s.
    keep_thr = min_p  # kept: exp(z - m) / s >= min_p / s  <=>  exp(z - m) >= min_p
    k = s
    if min_p > 0.0:
        k = 0.0
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            z = tl.load(x_row + offs, mask=offs < V, other=float("-inf")).to(tl.float32) / t
            e = tl.exp(z - m)
            k += tl.sum(tl.where(e >= keep_thr, e, 0.0), axis=0)
    inv_k = 1.0 / k
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        z = tl.load(x_row + offs, mask=offs < V, other=float("-inf")).to(tl.float32) / t
        e = tl.exp(z - m)
        tl.store(o_row + offs, tl.where(e >= keep_thr, e * inv_k, 0.0), mask=offs < V)


def temperature_softmax(x: torch.Tensor, temperature: torch.Tensor, min_p: torch.Tensor) -> torch.Tensor:
    """x: [R, V] logits (bf16/fp32, unit stride along V); temperature, min_p: [R] fp32 on the
    GPU (min_p 0 = no cut). Returns fp32 probabilities [R, V], rows summing to 1."""
    R, V = x.shape
    assert x.stride(1) == 1
    out = torch.empty(R, V, dtype=torch.float32, device=x.device)
    _temp_softmax_kernel[(R,)](x, x.stride(0), out, out.stride(0), temperature.contiguous(), min_p.contiguous(), V,
                               BLOCK=BLOCK)
    return out
