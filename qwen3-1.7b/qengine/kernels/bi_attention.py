"""Batch-invariant paged attention in Triton (phase 3, sub-step 6).

FlashInfer's batch-invariant attention does not run on sm_120 (it raises "the limit is SM100 /
SM103 / SM107"), so the batch-invariant mode uses this kernel for EVERY attention call: decode
tokens and prefill chunks alike.

Why FlashInfer's regular kernels are not batch-invariant: for long contexts and small batches
they split a request's keys into pieces processed in parallel and merged afterwards ("split-KV"),
and the split depends on how much other work the batch has. The prefill kernel also picks its
tile sizes from the query lengths. A token's softmax is then summed in a different order
depending on its neighbours.

Here every query row walks its keys in ONE fixed chain:

    one program = up to TOKENS query tokens of ONE request x the G query heads of ONE KV head
                  (GQA: G = Hq / Hkv query heads share a KV head, so they share the key loads)
    m = -inf, l = 0, acc = 0                       (fp32, per row)
    for c = 0, 64, 128, ... up to the program's last position:   always 64-key chunks from 0
        k, v = the chunk's keys, gathered through the page table (16 keys per page)
        s = q . k * scale; s = -inf where key > the row's position      (causal)
        online softmax: m' = max(m, max(s)); acc = acc * 2^(m - m') + 2^(s - m') @ v; l likewise
    out = acc / l

A row's result depends only on its query, its position and its keys: not on which other rows
share its program (each row of tl.dot is independent, see bi_matmul.py), not on the batch, not
on whether it runs in a prefill chunk or a decode step. A chunk that is entirely beyond a row's
position (the program runs up to its LAST token's position) changes nothing for that row: its
scores are -inf, so m' = m, the rescale factor is exactly 1 and the added terms are exactly 0.

Cost: no split-KV, so a single request with a long context runs only Hkv = 8 programs per
layer (the GPU has 36 SMs), and keys are not shared between query tiles as widely as in
FlashAttention. Measured in docs/BENCHMARKS.md (sub-step 6).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK_N = 64  # keys per chunk: part of the reduction order, so ONE value for every call


@triton.jit
def _bi_attention_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr, pos_ptr, indptr_ptr, indices_ptr, prog_ptr,
    stride_qt, stride_qh, stride_kb, stride_ks, stride_kh, stride_ot, stride_oh,
    scale_log2,
    G: tl.constexpr, TOKENS: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # BLOCK_M = TOKENS * G rounded up to a power of two >= 16 (tl.arange and the tensor-core
    # tile need that); the extra rows are invalid like the rows of missing tokens.
    pid = tl.program_id(0)
    kvh = tl.program_id(1)
    t0 = tl.load(prog_ptr + pid * 3)        # first token of this program (flat batch index)
    nt = tl.load(prog_ptr + pid * 3 + 1)    # number of tokens (1..TOKENS)
    req = tl.load(prog_ptr + pid * 3 + 2)   # which request: its row of the page table

    rows = tl.arange(0, BLOCK_M)
    tok = rows // G                          # rows = (token, group head), token-major
    head = kvh * G + rows % G
    valid = (tok < nt) & (rows < TOKENS * G)
    tok_idx = t0 + tl.minimum(tok, nt - 1)   # padded rows repeat the last token (never stored)
    pos = tl.load(pos_ptr + tok_idx).to(tl.int32)
    last_pos = tl.load(pos_ptr + t0 + nt - 1).to(tl.int32)  # tokens of a program are consecutive

    d = tl.arange(0, D)
    q = tl.load(q_ptr + tok_idx[:, None] * stride_qt + head[:, None] * stride_qh + d[None, :])
    page0 = tl.load(indptr_ptr + req)

    m = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    for c in range(0, last_pos + 1, BLOCK_N):
        keys = c + tl.arange(0, BLOCK_N)
        in_range = keys <= last_pos
        page = tl.load(indices_ptr + page0 + keys // PAGE, mask=in_range, other=0)
        off = page.to(tl.int64) * stride_kb + (keys % PAGE) * stride_ks + kvh * stride_kh
        k = tl.load(k_ptr + off[:, None] + d[None, :], mask=in_range[:, None], other=0.0)
        v = tl.load(v_ptr + off[:, None] + d[None, :], mask=in_range[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale_log2            # log2 domain: exp2 below
        s = tl.where(keys[None, :] <= pos[:, None], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(s - m_new[:, None])
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
    out = acc / l[:, None]
    tl.store(out_ptr + tok_idx[:, None] * stride_ot + head[:, None] * stride_oh + d[None, :],
             out.to(out_ptr.dtype.element_ty), mask=valid[:, None])


def build_programs(q_lens: list[int], tokens_per_program: int) -> list[tuple[int, int, int]]:
    """(first token, number of tokens, request) for each program: request i's q_lens[i] tokens
    (consecutive in the flat batch, in request order) cut into groups of tokens_per_program."""
    progs, t = [], 0
    for r, n in enumerate(q_lens):
        for s in range(0, n, tokens_per_program):
            progs.append((t + s, min(tokens_per_program, n - s), r))
        t += n
    return progs


def tokens_per_program(q_lens: list[int], group: int) -> int:
    """16 rows (the smallest tensor-core tile) when every request has one token (decode),
    else 64 rows. Not part of the numerics: rows of a tile are computed independently."""
    rows = 16 if max(q_lens) == 1 else 64
    return max(1, rows // group)


def bi_paged_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                       positions: torch.Tensor, indptr: torch.Tensor, indices: torch.Tensor,
                       programs: torch.Tensor, tokens: int, scale: float,
                       out: torch.Tensor | None = None) -> torch.Tensor:
    """q [T, Hq, D]; k/v_cache [num_blocks, PAGE, Hkv, D] (one layer); positions [T] (int64);
    indptr/indices: each request's pages (CSR, int32); programs [P, 3] int32 from
    build_programs(..., tokens). Writes out [T, Hq, D]."""
    T, Hq, D = q.shape
    _, page, Hkv, _ = k_cache.shape
    G = Hq // Hkv
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and k_cache.stride() == v_cache.stride()
    if out is None:
        out = torch.empty_like(q)
    grid = (programs.shape[0], Hkv)
    _bi_attention_kernel[grid](
        q, k_cache, v_cache, out, positions, indptr, indices, programs,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        out.stride(0), out.stride(1),
        scale * 1.4426950408889634,  # log2(e): exp(x) = exp2(x * log2(e))
        G=G, TOKENS=tokens, PAGE=page, D=D,
        BLOCK_M=max(16, triton.next_power_of_2(tokens * G)), BLOCK_N=BLOCK_N, num_warps=4, num_stages=2)
    return out
