"""One pass over a row of logits: logsumexp and the rank of the sampled token (phase 4).

    logprob(t) = x_t - logsumexp(x)          rank(t) = 1 + #{i : x_i > x_t}

log_softmax only shifts a row by a constant, so it keeps the order: the rank can be counted on
the raw logits, and the full [R, V] log_softmax matrix (64 x 151,936 fp32 = 39 MB written and
read again) never has to exist. Each program reads its bf16 row once (300 KB) and keeps three
running values:

    m    the largest logit so far
    s    sum of exp(x_i - m) so far; when m grows, s is rescaled by exp(m_old - m_new)
         ("online softmax", the same trick FlashAttention uses)
    cnt  how many logits are strictly larger than x_t

The blocks are visited in a fixed order and each row is reduced by one program, so the result
does not depend on the other rows in the batch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 4096


@triton.jit
def _lse_rank_kernel(x_ptr, stride_x, tok_ptr, lse_ptr, rank_ptr, V, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_x
    x_t = tl.load(base + tl.load(tok_ptr + row)).to(tl.float32)
    m = float("-inf")
    s = 0.0
    cnt = 0
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        # A block that is all -inf (masked tokens) leaves m_new = -inf, and exp(-inf - -inf) is
        # NaN: shift by 0 instead. The terms are exp(-inf) = 0 either way.
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        s = s * tl.exp(m - m_safe) + tl.sum(tl.exp(x - m_safe), axis=0)
        m = m_new
        cnt += tl.sum((x > x_t).to(tl.int32), axis=0)
    tl.store(lse_ptr + row, m + tl.log(s))
    tl.store(rank_ptr + row, cnt.to(tl.int64) + 1)


def lse_and_rank(x: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x: [L, V] logits (any float dtype, unit stride along V); tokens: [L] int64.
    Returns logsumexp [L] fp32 and rank [L] int64."""
    L, V = x.shape
    assert x.stride(1) == 1
    lse = torch.empty(L, dtype=torch.float32, device=x.device)
    rank = torch.empty(L, dtype=torch.int64, device=x.device)
    _lse_rank_kernel[(L,)](x, x.stride(0), tokens.contiguous(), lse, rank, V, BLOCK=BLOCK)
    return lse, rank
