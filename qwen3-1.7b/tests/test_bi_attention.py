"""Batch-invariant paged attention (phase 3, sub-step 6).

  * Accuracy: the phase 2 attention bound (vs fp32: atol = rtol = 1e-2, and not less accurate
    than our bf16 torch attention), on the same scattered paged batches as FlashInfer.
  * Invariance, bit-exact: a token's output is the same computed in a whole-prompt prefill, in
    any chunking of it, as a decode step, alone or next to other requests, and whatever the
    number of tokens per program.
"""

import pytest
import torch

from qengine.cache.paged_kv_cache import page_table_arrays
from qengine.kernels.bi_attention import bi_paged_attention, build_programs, tokens_per_program
from test_paged_kv_cache import CFG, LENS, _check_against_fp32, _queries, _scattered_batch

SCALE = CFG.head_dim ** -0.5
G = CFG.num_attention_heads // CFG.num_key_value_heads


def _bi(cache, seqs, lens, qs, layer, tokens=None):
    """Request i: its last qs[i].shape[0] positions of lens[i] are the queries (causal)."""
    q_lens = [q.shape[0] for q in qs]
    pos = torch.tensor([p for n, t in zip(lens, q_lens) for p in range(n - t, n)], device="cuda")
    indptr, indices, _ = page_table_arrays([s.block_ids() for s in seqs], lens)
    tokens = tokens or tokens_per_program(q_lens, G)
    progs = torch.tensor(build_programs(q_lens, tokens), dtype=torch.int32, device="cuda")
    k, v = cache.paged(layer)
    return bi_paged_attention(torch.cat(qs), k, v, pos, indptr.cuda(), indices.cuda(), progs, tokens, SCALE)


@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_bi_attention_accuracy(mode):
    cache, seqs, kv = _scattered_batch(160, seed=1, contiguous=False)
    tq = [1] * len(LENS) if mode == "decode" else [min(n, 37) for n in LENS]
    qs = _queries(tq, seed=2)
    for layer in range(2):
        _check_against_fp32(_bi(cache, seqs, LENS, qs, layer), qs, kv, layer)


def test_bi_attention_full_prompt_accuracy():
    """Every position of the longest sequence as queries (a whole-prompt prefill)."""
    cache, seqs, kv = _scattered_batch(160, seed=5, contiguous=False)
    i = LENS.index(max(LENS))
    qs = _queries([LENS[i]], seed=6)
    _check_against_fp32(_bi(cache, [seqs[i]], [LENS[i]], qs, 0), qs, [kv[i]], 0)


def test_bi_attention_is_invariant():
    cache, seqs, _ = _scattered_batch(160, seed=7, contiguous=False)
    i = LENS.index(max(LENS))
    n = LENS[i]                                     # 1000 positions
    s = seqs[i]
    q = _queries([n], seed=8)[0]
    full = _bi(cache, [s], [n], [q], 1)             # one prefill of every position

    def chunked(sizes):                             # prefill in chunks of the given sizes
        outs, end = [], 0
        for c in sizes:
            end += c
            outs.append(_bi(cache, [s], [end], [q[end - c:end]], 1))
        return torch.cat(outs)

    assert torch.equal(chunked([n]), full)
    assert torch.equal(chunked([1] * 20 + [n - 20])[:20], full[:20])   # first 20 as decode steps
    assert torch.equal(chunked([100, 37, 263, 600]), full)
    assert torch.equal(chunked([64] * 15 + [40]), full)
    for t in (1, 3, 32):                            # tokens per program does not matter
        assert torch.equal(_bi(cache, [s], [n], [q], 1, tokens=t), full)
    for p in (0, 15, 16, 63, 64, 500, n - 1):       # a decode step of position p
        assert torch.equal(_bi(cache, [s], [p + 1], [q[p:p + 1]], 1), full[p:p + 1])
    # inside a batch: other requests (decodes and chunks) before and after it
    others = [j for j in range(len(LENS)) if j != i]
    o_q = _queries([min(LENS[j], 9) for j in others], seed=9)
    lens = [LENS[j] for j in others[:2]] + [600] + [LENS[j] for j in others[2:]]
    qs = o_q[:2] + [q[500:600]] + o_q[2:]
    out = _bi(cache, [seqs[j] for j in others[:2]] + [s] + [seqs[j] for j in others[2:]], lens, qs, 1)
    start = sum(x.shape[0] for x in o_q[:2])
    assert torch.equal(out[start:start + 100], full[500:600])
