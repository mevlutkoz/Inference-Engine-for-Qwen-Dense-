"""Dynamic FP8 activation quantization: one E4M3 scale per token per 128 values (phase 6).

Runs right before every FP8 GEMM (4 per layer). For each token row and each group of 128
consecutive columns:

    scale = max(|x_group|, 1e-12) / 448          (fp32)
    q     = E4M3(x / scale)                      (round to nearest even)

Output: q [T, K] float8_e4m3fn and scale [T, K/128] fp32, contiguous: exactly the layout
FlashInfer's gemm_fp8_nt_groupwise reads with scale_major_mode="K".

Bit-identical to qengine/quant/fp8.quantize_act (the reference) on purpose: the division is
the IEEE round-to-nearest one (div_rn; Triton's default fp32 `/` is approximate) and the cast
rounds to nearest even, like torch's .to(float8_e4m3fn). tests/test_fp8_linear.py checks it.

One program handles one token and GROUPS_PER_PROG groups ([GROUPS_PER_PROG, 128] tile): the
max over axis 1 is the per-group amax. At decode (T = 1, K = 2560) that is 20 groups, so
4 groups per program gives 5 programs: enough parallelism for a 5 KB input, while a program
per group would spend more time launching than working.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from qengine.quant.fp8 import BLOCK, FP8_DTYPE, FP8_MAX

_EPS = 1e-12  # same as the reference: an all-zero group gets a tiny scale, not 0 / 0


@triton.jit
def _fp8_act_quant_kernel(x_ptr, q_ptr, s_ptr, stride_x, stride_q, n_groups,
                          GROUP: tl.constexpr, GROUPS_PER_PROG: tl.constexpr, FP8_MAX_C: tl.constexpr,
                          EPS: tl.constexpr):
    tok = tl.program_id(0)
    g = tl.program_id(1) * GROUPS_PER_PROG + tl.arange(0, GROUPS_PER_PROG)   # group indices
    cols = g[:, None] * GROUP + tl.arange(0, GROUP)[None, :]                  # [G, 128]
    mask = (g < n_groups)[:, None]
    x = tl.load(x_ptr + tok * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)                                          # [G]
    scale = tl.math.div_rn(tl.maximum(amax, EPS), FP8_MAX_C)
    q = tl.math.div_rn(x, scale[:, None]).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(q_ptr + tok * stride_q + cols, q, mask=mask)
    tl.store(s_ptr + tok * n_groups + g, scale, mask=g < n_groups)


def fp8_act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [T, K] bf16 (rows may be strided, columns contiguous) -> (q [T, K] e4m3, scale [T, K/128] fp32)."""
    assert x.dim() == 2 and x.stride(-1) == 1, "need contiguous columns"
    T, K = x.shape
    if K % BLOCK:
        raise ValueError(f"K={K} is not a multiple of the FP8 group size {BLOCK}")
    n_groups = K // BLOCK
    q = torch.empty(T, K, device=x.device, dtype=FP8_DTYPE)
    s = torch.empty(T, n_groups, device=x.device, dtype=torch.float32)
    if T == 0:
        return q, s
    gpp = 4
    _fp8_act_quant_kernel[(T, triton.cdiv(n_groups, gpp))](
        x, q, s, x.stride(0), q.stride(0), n_groups,
        GROUP=BLOCK, GROUPS_PER_PROG=gpp, FP8_MAX_C=FP8_MAX, EPS=_EPS, num_warps=4,
        enable_fp_fusion=False)  # see kernels/__init__.py: no FMA contraction, exact rounding
    return q, s
