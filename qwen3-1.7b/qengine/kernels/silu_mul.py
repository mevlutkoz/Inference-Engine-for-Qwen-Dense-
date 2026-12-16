"""Fused SiLU x mul for the SwiGLU MLP (phase 2, sub-step 5b).

Input is the fused gate_up GEMM output [T, 2*I]: columns 0..I-1 = gate, I..2I-1 = up.
Eager torch does `silu(gate)` (1 kernel, writes [T, I]) then `* up` (1 kernel, reads it back);
here both happen in one pass and the intermediate never touches VRAM.

Bit-identical to eager torch, on purpose:
  torch: s = bf16( g / (1 + expf(-g)) )   computed in fp32, IEEE division, accurate expf
         y = bf16( s * u )
  Triton's default `tl.exp` is a fast approximation (ex2.approx) and its default fp32 `/` is
  an approximate division; either would change the last bit of some results. So we call
  libdevice.exp (the same __nv_expf that torch's CUDA code uses) and div_rn (IEEE
  round-to-nearest division). tests/test_fused_kernels.py checks all 65536 bf16 gate values.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _silu_mul_kernel(gu_ptr, out_ptr, stride_gu, stride_out, n_cols, BLOCK: tl.constexpr):
    # 2-D grid: axis 0 = token, axis 1 = chunk of BLOCK columns. At decode (T = 1) and
    # I = 6144, BLOCK = 1024 gives 6 programs, enough to spread the 24 KB over several SMs.
    tok = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    g = tl.load(gu_ptr + tok * stride_gu + cols, mask=mask, other=0.0)
    u = tl.load(gu_ptr + tok * stride_gu + n_cols + cols, mask=mask, other=0.0)
    gf = g.to(tl.float32)
    s = tl.math.div_rn(gf, 1.0 + libdevice.exp(-gf)).to(g.dtype)  # round silu, like torch
    y = (s.to(tl.float32) * u.to(tl.float32)).to(g.dtype)
    tl.store(out_ptr + tok * stride_out + cols, y, mask=mask)


def silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    """[T, 2*I] -> silu(gate) * up, [T, I]."""
    assert gate_up.dim() == 2 and gate_up.stride(-1) == 1 and gate_up.shape[1] % 2 == 0
    T, two_i = gate_up.shape
    n = two_i // 2
    out = torch.empty(T, n, device=gate_up.device, dtype=gate_up.dtype)
    block = 1024
    _silu_mul_kernel[(T, triton.cdiv(n, block))](
        gate_up, out, gate_up.stride(0), out.stride(0), n, BLOCK=block, num_warps=4,
        enable_fp_fusion=False)  # see kernels/__init__.py
    return out
