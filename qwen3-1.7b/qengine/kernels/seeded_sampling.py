"""Seeded sampling whose random numbers belong to the request, not to the batch (phase 4).

The draw is an exponential race: token = argmax_i  p_i / E_i,  E_i ~ Exp(1) independent.
P(token i wins) = p_i exactly, and it needs no normalization: with p_i ∝ exp(x_i / T),

    argmax_i  (x_i - x_max) / T - log(E_i)

so one pass over the raw logits row is enough. The filters keep the tokens whose logit is at
or above a threshold (ties are kept, as HF does), so a kept set is defined by values only:

    top-k   x >= the k-th largest value              (torch.topk values: exact, no arithmetic)
    min-p   x >= x_max + T * ln(min_p)               (p_i / p_max >= min_p)
    top-p   x >= the smallest value whose "mass of strictly more likely kept tokens" is
            < top_p * (kept mass), found by one fixed-order scan over the sorted candidates

Why a request's tokens do not depend on the batch:
  * one program per row, every reduction walks the row in the same blocks in the same order;
  * the noise E_i comes from Philox keyed by key = mix(seed, output index) with counter =
    token id. Neither the row's position in the batch nor the other rows enter. A preempted
    request that is recomputed samples its next token at the same output index -> same key;
  * candidates are sorted values, and values do not depend on how ties are ordered.
Bit-identical logits (EngineConfig.batch_invariant) then give bit-identical tokens.

Why 64 random bits per token: E = -log1p(-u). Small E is what lets an unlikely token win.
A 24-bit uniform (fp32 rand) cannot go below 2^-24, which starves tokens with
p < ~6e-8 * p_max (measured in sub-step 1). u = hi * 2^-32 + lo * 2^-64 keeps fp32's relative
precision down to ~1e-19.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 2048     # logits per iteration of the row loops
CBLOCK = 1024    # candidates per iteration of the top-p scan

_MASK64 = (1 << 64) - 1


def _splitmix64(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def philox_key(seed: int, step: int) -> int:
    """64-bit-mixed key of (seed, output index), kept below 2^63 so it fits an int64 tensor.
    Mixing (not seed + step) keeps (seed 1, step 0) and (seed 0, step 1) unrelated."""
    return _splitmix64(_splitmix64(seed) ^ step) & ((1 << 63) - 1)


@triton.jit
def _seeded_race_kernel(x_ptr, stride_x, cand_ptr, stride_c, n_cand, x0_ptr, inv_t_ptr, thr_ptr,
                        top_p_ptr, key_ptr, out_ptr, V,
                        BLOCK: tl.constexpr, CBLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = x_ptr + pid.to(tl.int64) * stride_x
    x0 = tl.load(x0_ptr + pid)            # row max: exp((x - x0) / T) <= 1
    inv_t = tl.load(inv_t_ptr + pid)
    thr = tl.load(thr_ptr + pid)          # max(top-k threshold, min-p threshold), -inf if none
    top_p = tl.load(top_p_ptr + pid)
    key = tl.load(key_ptr + pid)

    if top_p < 1.0:
        # Kept mass Z after top-k and min-p (fixed block order -> same bits in any batch).
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, V, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(row + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
            acc += tl.where(x >= thr, tl.exp((x - x0) * inv_t), 0.0)
        target = top_p * tl.sum(acc, axis=0)
        # Scan the candidates (sorted, descending). excl = mass of the candidates before this
        # one. Within a tie group excl only grows, so "some member has excl < target" equals
        # "the group's first member does": the min kept value is the top-p threshold. Every
        # value above the k-th is among the candidates, so excl is the full mass above.
        carry = 0.0
        t_p = x0
        for start in range(0, n_cand, CBLOCK):
            offs = start + tl.arange(0, CBLOCK)
            v = tl.load(cand_ptr + pid.to(tl.int64) * stride_c + offs, mask=offs < n_cand,
                        other=float("-inf")).to(tl.float32)
            e = tl.where(v >= thr, tl.exp((v - x0) * inv_t), 0.0)
            excl = carry + tl.cumsum(e, axis=0) - e
            keep = (v >= thr) & (excl < target)
            t_p = tl.minimum(t_p, tl.min(tl.where(keep, v, float("inf")), axis=0))
            carry += tl.sum(e, axis=0)
        thr = tl.maximum(thr, t_p)

    # The race over the kept tokens.
    best = float("-inf")
    best_i = 0
    for start in range(0, V, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(row + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        r_hi, r_lo, _, _ = tl.randint4x(key, offs)
        u = r_hi.to(tl.float32) * 2.3283064365386963e-10 + r_lo.to(tl.float32) * 5.421010862427522e-20
        e = -libdevice.log1p(-u)           # Exp(1); u == 0 (p = 2^-64) gives E = 0, an instant win
        score = (x - x0) * inv_t - tl.log(e)
        score = tl.where((x >= thr) & (offs < V), score, float("-inf"))
        m = tl.max(score, axis=0)
        i = tl.argmax(score, axis=0, tie_break_left=True)
        better = m > best                   # strict: on a tie the earlier block (lower id) wins
        best_i = tl.where(better, start + i, best_i)
        best = tl.where(better, m, best)
    tl.store(out_ptr + pid, best_i)


def seeded_sample(x: torch.Tensor, cand: torch.Tensor | None, x0: torch.Tensor, temperature: torch.Tensor,
                  thr: torch.Tensor, top_p: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """x: [S, V] logits of the seeded rows (any float dtype, contiguous rows).
    cand: [S, C] sorted (descending) candidate values, needed when some top_p < 1.
    x0, temperature, thr, top_p: [S] fp32; keys: [S] int64. Returns int64 tokens [S]."""
    S, V = x.shape
    assert x.stride(1) == 1
    out = torch.empty(S, dtype=torch.int64, device=x.device)
    # The kernel reads element pid of each [S] input: they must be contiguous. (A column view
    # such as cand[:, 0] has stride C; reading it as contiguous gave rows the wrong x_max, and
    # since x_max also seeds the top-p threshold search, too low a threshold.)
    x0, temperature, thr, top_p, keys = (t.contiguous() for t in (x0, temperature, thr, top_p, keys))
    if cand is None:
        cand, n_cand = x0.view(S, 1), 0  # never read: the top-p branch needs top_p < 1
    else:
        assert cand.stride(1) == 1
        n_cand = cand.shape[1]
    _seeded_race_kernel[(S,)](x, x.stride(0), cand, cand.stride(0), n_cand, x0, 1.0 / temperature, thr,
                              top_p, keys, out, V, BLOCK=BLOCK, CBLOCK=CBLOCK)
    return out
