"""Scheduler unit tests (phase 3, sub-step 3): pure Python, no model. Each step "samples" a fixed
token, so only the scheduling decisions and the block bookkeeping are tested here; the engine
tests (test_engine.py) run the real model.
"""

import random

import pytest

from qengine.cache.block_pool import BlockPool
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
    s = Scheduler(BlockPool(20), max_batched_tokens=16)
    a = _req(40, max_new=3, rid="a")
    s.add(a)
    plans = [_plan(_step(s)[0]) for _ in range(5)]
    assert plans == [[("a", 16)], [("a", 16)], [("a", 8)], [("a", 1)], [("a", 1)]]
    assert a.output_ids == [7, 7, 7] and a.status is RequestStatus.FINISHED and a.finish_reason == "length"
    assert s.pool.num_free == s.pool.num_blocks


def test_running_decodes_come_first_and_new_prompt_fills_the_rest():
    s = Scheduler(BlockPool(40), max_batched_tokens=10)
    a, b = _req(3, rid="a", max_new=50), _req(3, rid="b", max_new=50)
    s.add(a)
    s.add(b)
    _step(s)  # both prefilled (3 + 3 <= 10)
    s.add(_req(100, rid="c"))
    out, _ = _step(s)
    assert _plan(out) == [("a", 1), ("b", 1), ("c", 8)]  # c gets what the decodes leave


def test_max_num_seqs_limits_admission():
    s = Scheduler(BlockPool(40), max_batched_tokens=100, max_num_seqs=2)
    for i in range(3):
        s.add(_req(5, rid=str(i)))
    out, _ = _step(s)
    assert [r.request_id for r, _ in out.scheduled] == ["0", "1"] and len(s.waiting) == 1


def test_fcfs_head_of_queue_is_not_overtaken():
    s = Scheduler(BlockPool(5), max_batched_tokens=200)  # 4 usable blocks = 64 positions
    s.add(_req(40, rid="big", max_new=20))    # 3 blocks
    _step(s)
    s.add(_req(30, rid="medium"))             # needs 2 blocks, only 1 free
    s.add(_req(5, rid="small"))               # would fit, but must not jump the queue
    out, _ = _step(s)
    assert _plan(out) == [("big", 1)]


def test_preempts_newest_and_recomputes_later():
    s = Scheduler(BlockPool(7), max_batched_tokens=200)  # 6 usable blocks = 96 positions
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
    s = Scheduler(BlockPool(4), max_batched_tokens=100)  # 48 positions
    with pytest.raises(ValueError, match="KV pool"):
        s.add(_req(40, max_new=20))


def test_eos_finishes_and_frees():
    s = Scheduler(BlockPool(10), max_batched_tokens=100)
    r = _req(5, max_new=50)
    s.add(r)
    _step(s, token=0)  # token 0 is EOS for _req
    assert r.finish_reason == "eos" and r.output_ids == [0] and s.pool.num_free == s.pool.num_blocks


@pytest.mark.parametrize("seed", range(5))
def test_random_workload_invariants(seed):
    """Random prompts, lengths and arrival times on a small pool: every step respects the budget,
    blocks held == blocks taken, every running request holds blocks for its computed tokens, and
    in the end every request has exactly max_new tokens and no block is leaked."""
    rnd = random.Random(seed)
    s = Scheduler(BlockPool(40), max_batched_tokens=64, max_num_seqs=8)  # 39 blocks = 624 positions
    pending = [(rnd.randrange(60), _req(rnd.randint(1, 200), max_new=rnd.randint(1, 80), rid=str(i)))
               for i in range(30)]
    reqs = [r for _, r in pending]
    step = 0
    while pending or s.has_unfinished():
        for t, r in [p for p in pending if p[0] <= step]:
            s.add(r)
            pending.remove((t, r))
        if s.has_unfinished():
            out, _ = _step(s)
            assert out.scheduled and out.num_tokens <= 64
            held = sum(len(r.seq.blocks) for r in s.running)
            assert held == s.pool.num_blocks - s.pool.num_free
            assert all(r.seq.capacity >= r.num_computed for r in s.running)
        step += 1
    assert all(len(r.output_ids) == r.params.max_new_tokens for r in reqs)
    assert s.pool.num_free == s.pool.num_blocks
    print(f"\nseed {seed}: {step} steps, {s.num_preemptions} preemptions")
