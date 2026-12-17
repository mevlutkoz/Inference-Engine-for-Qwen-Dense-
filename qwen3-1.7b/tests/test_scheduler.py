"""Scheduler unit tests (phase 3, sub-steps 3-4): pure Python, no model. Each step "samples" a
fixed token, so only the scheduling decisions and the block bookkeeping are tested here; the
engine tests (test_engine.py) run the real model.

The policy tests of sub-step 3 use enable_prefix_caching=False: their requests share token ids
(1, 2, 3, ...), so with caching they would hit each other's blocks and test something else. The
prefix-caching tests (sub-step 4) are at the end; the random invariant test runs both ways.
"""

import random
from collections import Counter

import pytest

from qengine.cache.block_pool import BlockPool, hash_block
from qengine.engine.request import Request, RequestStatus, SamplingParams
from qengine.engine.scheduler import Scheduler

BS = 16


def _req(prompt_len, max_new=10, rid=None):
    return Request(list(range(1, prompt_len + 1)), SamplingParams(max_new_tokens=max_new), {0}, BS, rid)


def _step(s: Scheduler, token=7):
    out = s.schedule()
    finished = s.update(out, [token] * len(out.scheduled))
    return out, finished


def _plan(out):
    return [(r.request_id, n) for r, n in out.scheduled]


def test_chunked_prefill_then_decode():
    s = Scheduler(BlockPool(20), max_batched_tokens=16, enable_prefix_caching=False)
    a = _req(40, max_new=3, rid="a")
    s.add(a)
    plans = [_plan(_step(s)[0]) for _ in range(5)]
    assert plans == [[("a", 16)], [("a", 16)], [("a", 8)], [("a", 1)], [("a", 1)]]
    assert a.output_ids == [7, 7, 7] and a.status is RequestStatus.FINISHED and a.finish_reason == "length"
    assert s.pool.num_free == s.pool.num_blocks


def test_running_decodes_come_first_and_new_prompt_fills_the_rest():
    s = Scheduler(BlockPool(40), max_batched_tokens=10, enable_prefix_caching=False)
    a, b = _req(3, rid="a", max_new=50), _req(3, rid="b", max_new=50)
    s.add(a)
    s.add(b)
    _step(s)  # both prefilled (3 + 3 <= 10)
    s.add(_req(100, rid="c"))
    out, _ = _step(s)
    assert _plan(out) == [("a", 1), ("b", 1), ("c", 8)]  # c gets what the decodes leave


def test_max_num_seqs_limits_admission():
    s = Scheduler(BlockPool(40), max_batched_tokens=100, max_num_seqs=2, enable_prefix_caching=False)
    for i in range(3):
        s.add(_req(5, rid=str(i)))
    out, _ = _step(s)
    assert [r.request_id for r, _ in out.scheduled] == ["0", "1"] and len(s.waiting) == 1


def test_fcfs_head_of_queue_is_not_overtaken():
    s = Scheduler(BlockPool(5), max_batched_tokens=200, enable_prefix_caching=False)  # 4 usable blocks = 64 positions
    s.add(_req(40, rid="big", max_new=20))    # 3 blocks
    _step(s)
    s.add(_req(30, rid="medium"))             # needs 2 blocks, only 1 free
    s.add(_req(5, rid="small"))               # would fit, but must not jump the queue
    out, _ = _step(s)
    assert _plan(out) == [("big", 1)]


def test_preempts_newest_and_recomputes_later():
    s = Scheduler(BlockPool(7), max_batched_tokens=200, enable_prefix_caching=False)  # 6 usable blocks = 96 positions
    a, b = _req(40, rid="a", max_new=20), _req(40, rid="b", max_new=20)
    s.add(a)
    s.add(b)
    _step(s)  # both prefilled: 3 blocks each, pool empty
    assert s.pool.num_free == 0
    for _ in range(8):  # positions 40..47 fit in the third blocks
        out, _ = _step(s)
        assert not out.preempted
    out, _ = _step(s)  # a reaches position 48: needs a 4th block -> b (newest) is preempted
    assert [r.request_id for r in out.preempted] == ["b"] and _plan(out) == [("a", 1)]
    assert b.status is RequestStatus.WAITING and b.num_computed == 0 and b.seq.blocks == []
    assert s.waiting[0] is b and b.num_preemptions == 1
    generated_before = list(b.output_ids)
    while a.status is not RequestStatus.FINISHED:
        _step(s)
    out, _ = _step(s)  # b comes back: prompt + everything it had generated, as one prefill
    assert _plan(out) == [("b", 40 + len(generated_before))]
    while s.has_unfinished():
        _step(s)
    assert len(b.output_ids) == 20 and s.pool.num_free == s.pool.num_blocks


def test_request_larger_than_pool_is_rejected():
    s = Scheduler(BlockPool(4), max_batched_tokens=100, enable_prefix_caching=False)  # 48 positions
    with pytest.raises(ValueError, match="KV pool"):
        s.add(_req(40, max_new=20))


def test_eos_finishes_and_frees():
    s = Scheduler(BlockPool(10), max_batched_tokens=100, enable_prefix_caching=False)
    r = _req(5, max_new=50)
    s.add(r)
    _step(s, token=0)  # token 0 is EOS for _req
    assert r.finish_reason == "eos" and r.output_ids == [0] and s.pool.num_free == s.pool.num_blocks


def _check_invariants(s: Scheduler):
    """Every block in use is held by exactly ref_cnt running requests; every other block is free;
    every running request holds blocks for all of its computed positions."""
    holders = Counter(b.block_id for r in s.running for b in r.seq.blocks)
    for b in s.pool.blocks[1:]:
        assert b.ref_cnt == holders.get(b.block_id, 0), (b, holders.get(b.block_id))
    assert len(holders) == s.pool.num_blocks - s.pool.num_free
    assert all(r.seq.capacity >= r.num_computed for r in s.running)


@pytest.mark.parametrize("caching", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_random_workload_invariants(seed, caching):
    """Random prompts (half of them sharing a random-length prefix with an earlier one), lengths
    and arrival times on a small pool: every step respects the budget and the block invariants;
    in the end every request has exactly max_new tokens and every block is free again."""
    rnd = random.Random(seed)
    s = Scheduler(BlockPool(40), max_batched_tokens=64, max_num_seqs=8, enable_prefix_caching=caching)
    prompts = []
    for i in range(30):
        own = [rnd.randrange(1000, 2000) for _ in range(rnd.randint(1, 120))]
        if prompts and rnd.random() < 0.5:
            base = rnd.choice(prompts)
            own = base[:rnd.randint(1, len(base))] + own
        prompts.append(own[:200])
    reqs = [Request(p, SamplingParams(max_new_tokens=rnd.randint(1, 80)), {0}, BS, str(i))
            for i, p in enumerate(prompts)]
    pending = [(rnd.randrange(60), r) for r in reqs]
    step = 0
    while pending or s.has_unfinished():
        for t, r in [p for p in pending if p[0] <= step]:
            s.add(r)
            pending.remove((t, r))
        if s.has_unfinished():
            out, _ = _step(s)
            assert out.scheduled and out.num_tokens <= 64
            _check_invariants(s)
        step += 1
    assert all(len(r.output_ids) == r.params.max_new_tokens for r in reqs)
    assert s.pool.num_free == s.pool.num_blocks
    hit = s.prefix_hit_tokens / max(1, s.prefix_query_tokens)
    print(f"\nseed {seed} caching {caching}: {step} steps, {s.num_preemptions} preemptions, "
          f"prefix hit rate {hit:.1%}, evictions {s.pool.num_evictions}")
    if caching:
        assert s.prefix_hit_tokens > 0


# ---------------------------------------------------------------- prefix caching (sub-step 4)

def _tokens(n, offset=0):
    return [1000 + offset + i for i in range(n)]


def test_hash_is_chained_over_the_prefix():
    a = hash_block(None, _tokens(16))
    b = hash_block(None, _tokens(16, offset=1))
    assert a != b and hash_block(None, _tokens(16)) == a          # deterministic, content-based
    # same 16 tokens after different prefixes: different hashes (K/V depends on the prefix)
    assert hash_block(a, _tokens(16, 50)) != hash_block(b, _tokens(16, 50))


def _run_to_end(s):
    while s.has_unfinished():
        _step(s)


def test_second_request_hits_full_blocks_of_the_first():
    s = Scheduler(BlockPool(20), max_batched_tokens=100)
    s.add(Request(_tokens(40), SamplingParams(max_new_tokens=3), {0}, BS, "a"))
    _run_to_end(s)  # a: 40 prompt + 3 generated; blocks 0, 1 full and cached
    b = Request(_tokens(40) + [5, 6], SamplingParams(max_new_tokens=1), {0}, BS, "b")
    s.add(b)
    out = s.schedule()
    assert _plan(out) == [("b", 42 - 32)]      # positions 0..31 came from the cache
    assert b.num_computed == 32 and s.prefix_hit_tokens == 32
    s.update(out, [7])
    assert s.pool.num_free == s.pool.num_blocks


def test_never_takes_the_whole_prompt_from_cache():
    s = Scheduler(BlockPool(20), max_batched_tokens=100)
    s.add(Request(_tokens(32), SamplingParams(max_new_tokens=1), {0}, BS, "a"))
    _run_to_end(s)
    b = Request(_tokens(32), SamplingParams(max_new_tokens=1), {0}, BS, "b")  # identical prompt
    s.add(b)
    out = s.schedule()
    # both blocks are cached, but the last token's logits are needed: block 1 is recomputed
    assert _plan(out) == [("b", 16)] and b.num_computed == 16


def test_hit_on_a_block_in_use_shares_it():
    s = Scheduler(BlockPool(20), max_batched_tokens=100)
    a = Request(_tokens(40), SamplingParams(max_new_tokens=50), {0}, BS, "a")
    s.add(a)
    _step(s)  # a prefilled, still running
    b = Request(_tokens(40) + [9], SamplingParams(max_new_tokens=50), {0}, BS, "b")
    s.add(b)
    _step(s)
    assert b.seq.blocks[:2] == a.seq.blocks[:2] and a.seq.blocks[0].ref_cnt == 2
    a_last = a.seq.blocks[2]
    assert a_last not in b.seq.blocks        # the partly filled block is never shared
    _check_invariants(s)


def test_eviction_is_lru_and_drops_the_hash():
    s = Scheduler(BlockPool(7), max_batched_tokens=200)  # 6 usable blocks
    s.add(Request(_tokens(33, 0), SamplingParams(max_new_tokens=1), {0}, BS, "old"))
    _run_to_end(s)   # "old": blocks 0,1 cached; freed tail first -> free queue ..., b2, b1, b0
    s.add(Request(_tokens(33, 500), SamplingParams(max_new_tokens=1), {0}, BS, "new"))
    _run_to_end(s)   # "new" takes 3 blocks from the head of the queue
    assert len(s.pool.cached) == 4 and s.pool.num_evictions == 0
    s.add(Request(_tokens(90, 900), SamplingParams(max_new_tokens=1), {0}, BS, "big"))  # 6 blocks
    _run_to_end(s)   # needs 6 blocks: evicts every cached block, oldest first
    assert s.pool.num_evictions == 4 and len(s.pool.cached) == 5  # big's own 5 full blocks
    again = Request(_tokens(33, 0) + [1], SamplingParams(max_new_tokens=1), {0}, BS, "again")
    s.add(again)
    s.schedule()
    assert again.num_computed == 0  # "old"'s blocks were evicted: no stale hit


def test_preempted_request_recovers_from_cache():
    s = Scheduler(BlockPool(7), max_batched_tokens=200)  # 6 usable blocks
    a = Request(_tokens(40, 0), SamplingParams(max_new_tokens=20), {0}, BS, "a")
    b = Request(_tokens(40, 300), SamplingParams(max_new_tokens=20), {0}, BS, "b")
    s.add(a)
    s.add(b)
    _step(s)
    for _ in range(8):
        _step(s)
    out, _ = _step(s)
    assert [r.request_id for r in out.preempted] == ["b"]
    # b's two full prompt blocks are free but still cached; a uses only the one block it needs
    while a.status is not RequestStatus.FINISHED:
        _step(s)
    out, _ = _step(s)
    assert out.scheduled[0][0] is b and b.num_computed >= 32  # recompute starts after the hits
    _run_to_end(s)
    assert len(b.output_ids) == 20 and s.pool.num_free == s.pool.num_blocks
