"""Paged KV cache, phase 3 sub-step 1: block pool, block tables, slots, FlashInfer paged attention.

Attention tolerance is the phase 2 FlashInfer criterion (plan section 6 of phase 2): vs an fp32
reference from the same bf16 inputs, atol = rtol = 1e-2, and FlashInfer not less accurate than our
bf16 torch attention. On top of it: block PLACEMENT must not change the result at all (bit-exact).
"""

import random

import pytest
import torch

from qengine.cache.block_pool import BlockPool
from qengine.cache.paged_kv_cache import (
    PagedKVCache, SequenceBlocks, bytes_per_block, page_table_arrays,
)
from qengine.config import Qwen3Config
from qengine.model.compare import strict_fp32
from qengine.model.layers.attention import _fi
from qengine.model.qwen3 import cached_attention

CFG = Qwen3Config.from_model_dir("models/Qwen3-1.7B")
BS = 16


# ---------------------------------------------------------------- block pool (host only)

def test_pool_allocate_free_and_counts():
    pool = BlockPool(10)
    assert pool.num_blocks == 9 and pool.num_free == 9  # block 0 = null block
    a = pool.allocate(4)
    assert [b.block_id for b in a] == [1, 2, 3, 4] and all(b.ref_cnt == 1 for b in a)
    assert pool.num_free == 5
    pool.free(a)
    assert pool.num_free == 9
    with pytest.raises(RuntimeError, match="double free"):
        pool.free(a)


def test_pool_never_hands_out_null_block():
    pool = BlockPool(5)
    got = pool.allocate(4)
    assert 0 not in [b.block_id for b in got]
    with pytest.raises(RuntimeError, match="out of KV blocks"):
        pool.allocate(1)
    with pytest.raises(ValueError, match="null block"):
        pool.free([pool.null_block])


def test_pool_failed_allocation_takes_nothing():
    pool = BlockPool(6)
    pool.allocate(3)
    with pytest.raises(RuntimeError):
        pool.allocate(3)  # only 2 free
    assert pool.num_free == 2


def test_free_order_is_lru_and_tail_first():
    """Freed blocks go to the queue's tail, the sequence's LAST block first, so the oldest free
    block (and, within a sequence, the prefix) is reused last."""
    pool = BlockPool(8)
    a, b = pool.allocate(3), pool.allocate(2)        # a = 1,2,3   b = 4,5
    assert pool.free_queue.ids() == [6, 7]
    pool.free(a)
    assert pool.free_queue.ids() == [6, 7, 3, 2, 1]  # tail-first within a
    pool.free(b)
    assert pool.free_queue.ids() == [6, 7, 3, 2, 1, 5, 4]
    assert [x.block_id for x in pool.allocate(3)] == [6, 7, 3]


def test_shared_block_returns_only_after_last_reference():
    pool = BlockPool(4)
    (blk,) = pool.allocate(1)
    blk.ref_cnt += 1  # a second request shares it (what a prefix-cache hit does, sub-step 4)
    pool.free([blk])
    assert pool.num_free == 2 and blk.ref_cnt == 1
    pool.free([blk])
    assert pool.num_free == 3


def test_free_queue_remove_from_middle():
    pool = BlockPool(6)
    q = pool.free_queue
    q.remove(pool.blocks[3])
    assert q.ids() == [1, 2, 4, 5] and len(q) == 4


# ---------------------------------------------------------------- block tables and slots

def test_sequence_blocks_and_slot_mapping():
    pool = BlockPool(20)
    pool.allocate(6)  # blocks 1..6 taken by someone else
    seq = SequenceBlocks(BS)
    assert seq.blocks_needed(1) == 1 and seq.blocks_needed(16) == 1 and seq.blocks_needed(17) == 2
    seq.grow(pool, 40)
    assert seq.block_ids() == [7, 8, 9] and seq.capacity == 48
    assert seq.slot_mapping(0, 3) == [112, 113, 114]
    assert seq.slot_mapping(15, 17) == [7 * 16 + 15, 8 * 16 + 0]
    assert seq.slot_mapping(35, 36) == [9 * 16 + 3]
    seq.grow(pool, 48)  # still fits: nothing new
    assert seq.block_ids() == [7, 8, 9]
    with pytest.raises(ValueError):
        seq.slot_mapping(40, 49)
    seq.free(pool)
    assert pool.num_free == 19 - 6 and seq.blocks == []


def test_page_table_arrays():
    indptr, indices, last = page_table_arrays([[7, 3, 12], [5], [9, 2]], [40, 16, 17])
    assert indptr.tolist() == [0, 3, 4, 6]
    assert indices.tolist() == [7, 3, 12, 5, 9, 2]
    assert last.tolist() == [8, 16, 1]
    assert indptr.dtype == indices.dtype == last.dtype == torch.int32


def test_bytes_per_block_matches_storage():
    assert bytes_per_block(CFG, torch.bfloat16) == 16 * 112 * 1024  # 1.75 MiB
    cache = PagedKVCache(CFG, 3, "cuda", torch.bfloat16)
    assert cache.nbytes == 3 * bytes_per_block(CFG, torch.bfloat16)


# ---------------------------------------------------------------- FlashInfer on scattered blocks

LENS = [1, 15, 16, 17, 100, 1000]  # block-boundary cases + a long one


def _scattered_batch(num_blocks: int, seed: int, contiguous: bool):
    """Write each sequence's random K/V into the paged cache through its slots. contiguous=True
    gives blocks 1, 2, 3, ... in order; False interleaves and shuffles them (a fragmented pool)."""
    rnd = random.Random(seed)
    cache = PagedKVCache(CFG, num_blocks, "cuda", torch.bfloat16)
    if not contiguous:
        junk = cache.pool.allocate(cache.pool.num_free)
        rnd.shuffle(junk)
        cache.pool.free(junk)  # the free queue is now a random permutation
    g = torch.Generator(device="cuda").manual_seed(seed)
    H, D = CFG.num_key_value_heads, CFG.head_dim
    seqs, kv = [], []
    for n in LENS:
        s = SequenceBlocks(BS)
        s.grow(cache.pool, n)
        k = torch.randn(n, H, D, device="cuda", generator=g).to(torch.bfloat16)
        v = torch.randn(n, H, D, device="cuda", generator=g).to(torch.bfloat16)
        slots = torch.tensor(s.slot_mapping(0, n), device="cuda")
        for layer in range(2):  # two layers: the layer index must select the right slab
            ks, vs = cache.slots(layer)
            ks.index_copy_(0, slots, k * (layer + 1))
            vs.index_copy_(0, slots, v)
        seqs.append(s)
        kv.append((k, v))
    return cache, seqs, kv


def _queries(tq_list, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(t, CFG.num_attention_heads, CFG.head_dim, device="cuda", generator=g).to(torch.bfloat16)
            for t in tq_list]


def _decode(cache, seqs, qs, layer):
    fi = _fi()
    w = fi.BatchDecodeWithPagedKVCacheWrapper(torch.zeros(128 << 20, dtype=torch.uint8, device="cuda"), "NHD")
    indptr, indices, last = page_table_arrays([s.block_ids() for s in seqs], LENS)
    w.plan(indptr, indices, last, CFG.num_attention_heads, CFG.num_key_value_heads, CFG.head_dim, BS,
           q_data_type=torch.bfloat16, sm_scale=CFG.head_dim ** -0.5)
    return w.run(torch.cat(qs), cache.paged(layer))


def _prefill(cache, seqs, qs, layer):
    fi = _fi()
    w = fi.BatchPrefillWithPagedKVCacheWrapper(torch.zeros(128 << 20, dtype=torch.uint8, device="cuda"), "NHD")
    indptr, indices, last = page_table_arrays([s.block_ids() for s in seqs], LENS)
    qo = torch.tensor([0] + [q.shape[0] for q in qs], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    w.plan(qo, indptr, indices, last, CFG.num_attention_heads, CFG.num_key_value_heads, CFG.head_dim, BS,
           causal=True, q_data_type=torch.bfloat16, sm_scale=CFG.head_dim ** -0.5)
    return w.run(torch.cat(qs), cache.paged(layer))


def _check_against_fp32(out, qs, kv, layer):
    scale = CFG.head_dim ** -0.5
    o = 0
    for q, (k, v) in zip(qs, kv):
        k = k * (layer + 1)
        got = out[o:o + q.shape[0]].float()
        o += q.shape[0]
        with strict_fp32():
            ref = cached_attention(q.float(), k.float(), v.float(), scale)
        err = (got - ref).abs().max().item()
        err_torch = (cached_attention(q, k, v, scale).float() - ref).abs().max().item()
        torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)
        assert err <= err_torch, (q.shape[0], k.shape[0], err, err_torch)


@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_paged_attention_on_scattered_blocks(mode):
    """A batch of 6 sequences whose blocks are scattered over a shuffled pool: every sequence's
    output matches its own fp32 attention (phase 2 bound), for two layers."""
    num_blocks = 160
    cache, seqs, kv = _scattered_batch(num_blocks, seed=1, contiguous=False)
    ids = [i for s in seqs for i in s.block_ids()]
    assert ids != sorted(ids)  # really scattered
    # decode: one query per sequence; prefill: the last min(n, 37) positions are new (a chunk)
    tq = [1] * len(LENS) if mode == "decode" else [min(n, 37) for n in LENS]
    qs = _queries(tq, seed=2)
    run = _decode if mode == "decode" else _prefill
    for layer in range(2):
        _check_against_fp32(run(cache, seqs, qs, layer), qs, kv, layer)


@pytest.mark.parametrize("mode", ["decode", "prefill"])
def test_block_placement_does_not_change_result(mode):
    """Same K/V in blocks 1, 2, 3, ... or in shuffled blocks: bit-identical output. The block table
    only redirects memory reads; it must not change any arithmetic."""
    tq = [1] * len(LENS) if mode == "decode" else [min(n, 37) for n in LENS]
    qs = _queries(tq, seed=3)
    run = _decode if mode == "decode" else _prefill
    outs = []
    for contiguous in (True, False):
        cache, seqs, _ = _scattered_batch(160, seed=4, contiguous=contiguous)
        outs.append(run(cache, seqs, qs, layer=1))
    assert torch.equal(outs[0], outs[1])


# ---------------------------------------------------------------- KV pool size from a profile run

def test_profiled_pool_fits_with_the_largest_forward():
    """Allocate exactly the profiled number of blocks, then run the largest forward (the token
    budget) again: the peak stays within total x utilization. Nothing here is a hand-picked size."""
    import gc

    from qengine.cache.kv_cache import KVCache
    from qengine.cache.paged_kv_cache import profile_num_blocks
    from qengine.config import EngineConfig
    from qengine.engine.generate import generate
    from qengine.model.qwen3 import build_model

    model, _ = build_model("models/Qwen3-1.7B", "cuda", torch.bfloat16, engine=EngineConfig())
    tokens, util = 512, 0.90
    r = profile_num_blocks(model, tokens, util)
    assert r["budget"] == int(r["total"] * util) - r["in_use"] - r["activations"] - r["reserve"]
    assert r["in_use"] >= r["weights"] + r["non_torch"]
    assert r["activations"] > 0 and r["num_blocks"] * r["bytes_per_block"] <= r["budget"]
    print(f"\n{r['num_blocks']} blocks = {r['num_blocks'] * 16} positions, "
          f"activations {r['activations'] / 2**20:.0f} MiB, non-torch {r['non_torch'] / 2**20:.0f} MiB")
    pool = PagedKVCache(CFG, r["num_blocks"], "cuda", torch.bfloat16)
    scratch = KVCache(CFG, tokens + 16, "cuda", torch.bfloat16)  # the profile run's forward again
    torch.cuda.reset_peak_memory_stats()
    generate(model, scratch, [1000] * tokens, 1, set(), ignore_eos=True)
    # the scratch cache stands in for the pool's own slots here, so count it as activation-free
    peak = torch.cuda.max_memory_allocated() - scratch.nbytes
    free, total = torch.cuda.mem_get_info()
    used = peak + r["non_torch"]
    assert used <= total * util, (used / 2**30, total * util / 2**30)
    del model, pool, scratch
    gc.collect()
    torch.cuda.empty_cache()
