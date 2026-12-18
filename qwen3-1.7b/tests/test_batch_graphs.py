"""CUDA graphs for decode-only batches (phase 3, sub-step 5).

  * Zero caching-allocator calls over 50 replayed decode steps (the phase 2 criterion, now for a
    padded batch through the runner).
  * Graph == eager, bit for bit, when both run the same rows: B real requests in a size-B graph,
    and R real requests padded to B (eager reproduces the padding with dummy requests that read
    and write the null block, exactly what the graph's padded rows do).
"""

import gc

import pytest
import torch

from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks
from qengine.config import EngineConfig
from qengine.engine.model_runner import ModelRunner, StepRequest
from qengine.model.qwen3 import build_model

M17 = "models/Qwen3-1.7B"


@pytest.fixture(scope="module")
def setup():
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig())
    cache = PagedKVCache(model.cfg, 800, "cuda", torch.bfloat16)  # 64 requests x <= 12 blocks
    eager = ModelRunner(model, cache, cuda_graph=False)
    graph = ModelRunner(model, cache, cuda_graph=True)
    yield model, cache, eager, graph
    del eager, graph, cache, model
    gc.collect()
    torch.cuda.empty_cache()


def _prefilled(runner, n, base=1000):
    """n requests with different prompts (lengths 5..), prefilled; returns (seqs, prompt lengths)."""
    seqs, lens = [], []
    for i in range(n):
        prompt = [base + 7 * i + j for j in range(5 + 3 * (i % 40))]  # 5..122 tokens
        s = SequenceBlocks()
        s.grow(runner.cache.pool, len(prompt) + 60)  # room for the decode steps of the tests
        runner.forward([StepRequest(s, prompt, 0)])
        seqs.append(s)
        lens.append(len(prompt))
    return seqs, lens


def _free_all(cache, seqs):
    for s in seqs:
        s.free(cache.pool)


def test_graph_decode_makes_no_allocator_calls(setup):
    _, cache, _, graph = setup
    seqs, lens = _prefilled(graph, 5)  # bucket 8: 3 padded rows
    step = lambda k: graph.forward([StepRequest(s, [500 + k], n + k) for s, n in zip(seqs, lens)])  # noqa: E731
    for k in range(3):
        step(k)
    torch.cuda.synchronize()
    s0 = torch.cuda.memory_stats()
    try:
        for k in range(3, 53):
            step(k)
        torch.cuda.synchronize()
        s1 = torch.cuda.memory_stats()
    finally:
        _free_all(cache, seqs)
    for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated",
                "allocated_bytes.all.current"):
        assert s1[key] == s0[key], f"{key}: {s0[key]} -> {s1[key]}"


@pytest.mark.parametrize("B", [1, 8, 64])
def test_full_bucket_graph_equals_eager(setup, B):
    _, cache, eager, graph = setup
    seqs, lens = _prefilled(eager, B)
    reqs = [StepRequest(s, [700 + i], n) for i, (s, n) in enumerate(zip(seqs, lens))]
    try:
        out_e = eager.forward(reqs).clone()
        out_g = graph.forward(reqs).clone()  # writes the same K/V to the same slots again
    finally:
        _free_all(cache, seqs)
    assert torch.equal(out_e, out_g)


@pytest.mark.parametrize("R,B", [(5, 8), (11, 16), (33, 48)])
def test_padded_graph_equals_eager_with_null_block_dummies(setup, R, B):
    _, cache, eager, graph = setup
    seqs, lens = _prefilled(eager, R)
    reqs = [StepRequest(s, [700 + i], n) for i, (s, n) in enumerate(zip(seqs, lens))]
    try:
        out_g = graph.forward(reqs).clone()
        dummy = SequenceBlocks()
        dummy.blocks = [cache.pool.null_block]  # what a padded graph row uses: token 0, position 0, slot 0
        out_e = eager.forward(reqs + [StepRequest(dummy, [0], 0) for _ in range(B - R)])[:R].clone()
    finally:
        _free_all(cache, seqs)
    assert out_g.shape[0] == R
    assert torch.equal(out_e, out_g)
