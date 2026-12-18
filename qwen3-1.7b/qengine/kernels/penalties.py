"""Repetition, frequency and presence penalties in one pass over the logits (phase 4).

For every penalized row (vLLM V1 order and formulas):

    seen      = token appeared in the prompt or in the output so far
    x         = x / rep   if seen and x > 0          (repetition, HF/CTRL formula; computed as
                                                      x * fp32(1 / rep), the reciprocal taken
                                                      in double, exactly as HF does)
                x * rep   if seen and x <= 0
    x         = x - freq * count_out                  (frequency: once per occurrence)
    x         = x - pres * (count_out > 0)            (presence: once)

The counts live in a pool owned by the Sampler, one row ("slot") per request, updated on the
GPU after every sampled token, so the kernel reads them in place: no [R, V] gather copy.

Launched with enable_fp_fusion=False: otherwise the compiler may fuse `x - freq * c` into one
FMA, which rounds once instead of twice and no longer matches the plain-torch result bit for bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 4096


@triton.jit
def _penalty_kernel(x_ptr, stride_x, rows_ptr, slots_ptr, counts_ptr, seen_ptr, stride_pool,
                    rep_ptr, inv_rep_ptr, freq_ptr, pres_ptr, V, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < V
    row = tl.load(rows_ptr + pid).to(tl.int64)
    slot = tl.load(slots_ptr + pid).to(tl.int64)
    rep = tl.load(rep_ptr + pid)
    inv_rep = tl.load(inv_rep_ptr + pid)
    freq = tl.load(freq_ptr + pid)
    pres = tl.load(pres_ptr + pid)
    xp = x_ptr + row * stride_x + offs
    x = tl.load(xp, mask=m, other=0.0)
    c = tl.load(counts_ptr + slot * stride_pool + offs, mask=m, other=0)
    in_prompt = tl.load(seen_ptr + slot * stride_pool + offs, mask=m, other=0)
    seen = (c > 0) | (in_prompt != 0)
    # HF divides by a Python float, which PyTorch's CUDA kernel turns into x * inv with
    # inv = fp32(1 / rep) computed in double (measured: bit-identical for 1.1, 1.2, 1.3, 0.8;
    # a true fp32 division differs by 1 ulp on 23% of values, and fp32(1) / fp32(1.1) differs
    # too). We match HF, our correctness reference: inv_rep is computed by the host in double.
    # vLLM divides by a tensor (true division), so it differs from HF by <= 1 ulp.
    x = tl.where(seen, tl.where(x > 0, x * inv_rep, x * rep), x)
    x = x - freq * c.to(tl.float32)
    x = x - tl.where(c > 0, pres, 0.0)
    tl.store(xp, x, mask=m)


def apply_penalties(x: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor, counts: torch.Tensor,
                    prompt_seen: torch.Tensor, rep: torch.Tensor, inv_rep: torch.Tensor, freq: torch.Tensor,
                    pres: torch.Tensor) -> None:
    """In place on fp32 logits x [R, V]. rows/slots: [P] int64 (the penalized rows and their
    slots in counts [S, V] int32 / prompt_seen [S, V] bool); rep/inv_rep/freq/pres: [P] fp32,
    inv_rep = fp32(1 / rep) computed in double."""
    assert x.dtype == torch.float32 and x.stride(1) == 1
    P, V = rows.numel(), x.shape[1]
    if P == 0:
        return
    grid = (P, triton.cdiv(V, BLOCK))
    _penalty_kernel[grid](x, x.stride(0), rows, slots, counts, prompt_seen, counts.stride(0), rep, inv_rep, freq, pres, V,
                          BLOCK=BLOCK, enable_fp_fusion=False)
