"""Batch-invariant matmul: out = x @ W.T with a reduction order that does not depend on M
(phase 3, sub-step 6).

Why cuBLAS is not batch-invariant: for each shape it picks a different kernel (tile sizes,
split-K: the K dimension cut into pieces reduced by different blocks and then summed). bf16
products summed in a different order round differently, so the same row of x gives slightly
different outputs when it shares the GEMM with 0 or 63 other rows (sub-step 2 measured 0.1-45%
of the elements differing).

Here the reduction over K is ONE fixed chain, the same for every M:

    out tile [BLOCK_M x BLOCK_N]           one program per tile, no split-K
    acc = 0 (fp32)
    for k0 in 0, BLOCK_K, 2*BLOCK_K, ... K:  always the same chunks, in the same order
        acc += x[rows, k0:k0+BLOCK_K] @ W[cols, k0:k0+BLOCK_K].T   (tensor cores)
    out = bf16(acc)                          one rounding at the end

On this GPU tl.dot becomes a chain of mma instructions, each adding a 16-wide slice of K into
the fp32 accumulator, from k = 0 upwards. An output element (i, j) is therefore the same
sequence of operations on row i of x and row j of W whatever M is, wherever row i sits in its
tile, and even whatever the tile shape is: BLOCK_M, BLOCK_N and BLOCK_K only decide how the work
is cut into programs and how many slices one loop iteration takes, not the order of the slices.
Measured: 11 tile configurations give bit-identical outputs on all five GEMM shapes of the model
(tests/test_bi_matmul.py keeps checking the two used here). What WOULD break invariance is
split-K (two partial sums added at the end), which cuBLAS uses for some shapes.

That lets us use two configurations, like cuBLAS picking a kernel per shape, without losing
invariance: a small-M one for decode steps and a large-M one for prefill steps.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages), chosen by benchmarks/bi_matmul_bench.py
# (L2-cold weights): small-M = as fast as cuBLAS at M = 1..64 (decode), large-M = as fast as
# cuBLAS at M = 2048 (prefill). Both compute the same bits (see above).
CONFIG_SMALL_M = (64, 64, 64, 4, 3)
CONFIG_LARGE_M = (128, 128, 64, 8, 3)
SMALL_M_MAX = 64


@triton.jit
def _bi_matmul_kernel(x_ptr, w_ptr, out_ptr, M, N, K,
                      stride_xm, stride_wn, stride_om,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Axis 0 runs over N: neighbouring programs read the same rows of x (cache-friendly) and
    # different slices of W, which is read exactly once per row tile.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rm[:, None] * stride_xm + rk[None, :]
    w_ptrs = w_ptr + rn[:, None] * stride_wn + rk[None, :]
    m_ok = rm[:, None] < M
    n_ok = rn[:, None] < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # K is a multiple of BLOCK_K (checked on the host), so no K mask: every chunk is full.
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=m_ok, other=0.0)
        b = tl.load(w_ptrs, mask=n_ok, other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)  # acc += a @ b.T, fp32 accumulation
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    out_ptrs = out_ptr + rm[:, None] * stride_om + rn[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_ok & (rn[None, :] < N))


def bi_matmul(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None,
              config: tuple | None = None) -> torch.Tensor:
    """x [..., K] @ w[N, K].T -> [..., N], batch-invariant. `config` overrides the tile
    configuration (benchmark and tests)."""
    K = x.shape[-1]
    M = x.numel() // K
    bm, bn, bk, warps, stages = config or (CONFIG_SMALL_M if M <= SMALL_M_MAX else CONFIG_LARGE_M)
    N = w.shape[0]
    assert w.shape[1] == K and w.stride(1) == 1, "w must be [N, K] with contiguous rows"
    assert K % bk == 0, f"K={K} must be a multiple of BLOCK_K={bk}"
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if out is None:
        out = torch.empty(M, N, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(N, bn), triton.cdiv(M, bm))
    _bi_matmul_kernel[grid](x2, w, out, M, N, K, x2.stride(0), w.stride(0), out.stride(0),
                            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)
    return out.view(*x.shape[:-1], N)
