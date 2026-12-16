"""Phase 2, sub-step 2: no avoidable allocation or host<->device traffic in a decode step.

What eager PyTorch can guarantee (checked here):
  * no host->device copy inside decode steps (the next token never leaves the GPU),
  * no new cudaMalloc segment and no growth of allocated memory over 100 decode steps,
  * RoPE table rows bit-identical to on-the-fly cos/sin,
  * copy-free GQA attention equal to the reference attention.
"Zero allocator calls per step" needs CUDA graph replay (sub-step 6): tested at the end of
this file, together with the graph path's host->device traffic (only FlashInfer's per-step
plan metadata) and graph-vs-eager equality.
"""

import gc

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from qengine.cache.kv_cache import KVCache
from qengine.config import EngineConfig, Qwen3Config
from qengine.engine.generate import generate
from qengine.model.compare import strict_fp32
from qengine.model.layers import RotaryEmbedding
from qengine.model.qwen3 import build_model, cached_attention, causal_attention

M06, M17 = "models/Qwen3-0.6B", "models/Qwen3-1.7B"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rope_table_bit_identical(dtype):
    cfg = Qwen3Config.from_model_dir(M17)
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).cuda()
    rope.precompute(4096, dtype)
    for start, n in [(0, 1), (0, 23), (17, 1), (4000, 96)]:
        c, s = rope(torch.arange(start, start + n, device="cuda"), dtype)
        tc, ts = rope.table_slice(start, n)
        assert torch.equal(c, tc) and torch.equal(s, ts)


@pytest.mark.parametrize("tq,tk", [(1, 1), (1, 37), (37, 37), (5, 40)])
def test_cached_attention_matches_reference(tq, tk):
    cfg = Qwen3Config.from_model_dir(M06)
    g = torch.Generator(device="cuda").manual_seed(tq * 100 + tk)
    q = torch.randn(tq, cfg.num_attention_heads, cfg.head_dim, device="cuda", generator=g)
    k = torch.randn(tk, cfg.num_key_value_heads, cfg.head_dim, device="cuda", generator=g)
    v = torch.randn(tk, cfg.num_key_value_heads, cfg.head_dim, device="cuda", generator=g)
    with strict_fp32():
        a = cached_attention(q, k, v, cfg.head_dim ** -0.5)
        b = causal_attention(q, k, v, cfg.head_dim ** -0.5)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_cached_attention_gqa_order():
    # Pitfall 5 again for the new code path: one key -> output head h = v of KV head h // groups.
    cfg = Qwen3Config.from_model_dir(M06)
    Hq, Hk, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q = torch.randn(1, Hq, D, device="cuda")
    k = torch.randn(1, Hk, D, device="cuda")
    v = torch.arange(Hk, device="cuda", dtype=torch.float32)[None, :, None].expand(1, Hk, D).contiguous()
    out = cached_attention(q, k, v, 1.0)
    for h in range(Hq):
        assert torch.all(out[0, h] == h // (Hq // Hk))


@pytest.fixture(scope="module")
def shared():
    # ONE engine model + cache for the whole file (two would not fit in 8 GB). The layers are
    # the same for both decode paths; generate() picks eager or graph from model.engine, so
    # each test sets the path it checks.
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig())
    cache = KVCache(model.cfg, 4096, "cuda", torch.bfloat16)
    yield model, cache
    del model, cache
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture
def engine(shared):
    """The eager decode path (sub-step 2 guarantees)."""
    shared[0].engine = EngineConfig(cuda_graph=False)
    yield shared
    shared[0].engine = EngineConfig()


def test_no_memory_growth_over_100_decode_steps(engine):
    model, cache = engine
    prompt = list(range(1000, 1023))
    generate(model, cache, prompt, 20, set(), ignore_eos=True)  # warm the caching allocator
    torch.cuda.synchronize()
    s0 = torch.cuda.memory_stats()
    generate(model, cache, prompt, 101, set(), ignore_eos=True)
    torch.cuda.synchronize()
    s1 = torch.cuda.memory_stats()
    assert s1["segment.all.allocated"] == s0["segment.all.allocated"], "new cudaMalloc during decode"
    assert s1["allocated_bytes.all.current"] == s0["allocated_bytes.all.current"], "memory grew"
    per_step = (s1["allocation.all.allocated"] - s0["allocation.all.allocated"]) / 101
    print(f"\ncaching-allocator allocations per step (eager): {per_step:.0f} (CUDA graphs remove these)")


def test_no_host_to_device_copy_in_decode(engine):
    model, cache = engine
    prompt = list(range(1000, 1023))
    generate(model, cache, prompt, 3, set(), ignore_eos=True)
    steps = 10
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        generate(model, cache, prompt, steps + 1, set(), ignore_eos=True)
    h2d = sum(e.count for e in prof.key_averages() if "HtoD" in e.key)
    assert h2d == 1, f"expected only the prompt upload, got {h2d} host->device copies"


# ---------------- sub-step 6: CUDA graph decode ----------------

@pytest.fixture
def graph_engine(shared):
    shared[0].engine = EngineConfig()
    return shared


def _graph_ready(model, cache, prompt):
    """Prefill eagerly, then return the captured decode graph set to the first decode step."""
    from qengine.engine.cuda_graph import decode_graph

    model.model.rotary_emb.precompute(cache.max_len, torch.bfloat16)
    ids = torch.tensor(prompt, device="cuda")
    nxt = torch.argmax(model(ids, last_only=True, kv_cache=cache, start_pos=0)[0]).view(1)
    return decode_graph(model, cache, nxt, len(prompt))


def test_graph_decode_makes_no_allocator_calls(graph_engine):
    """The criterion moved here from sub-step 2: allocator counters unchanged across 100 decode
    steps. A replay reuses the addresses recorded at capture, so not even the caching
    allocator is asked for memory (eager: ~1000 allocations per step)."""
    model, cache = graph_engine
    prompt = list(range(1000, 1023))
    graph = _graph_ready(model, cache, prompt)
    pos = len(prompt)
    for _ in range(3):  # FlashInfer plan's first calls
        graph.step(pos + 1)
        pos += 1
    torch.cuda.synchronize()
    s0 = torch.cuda.memory_stats()
    for _ in range(100):
        graph.step(pos + 1)
        int(graph.ids)
        pos += 1
    torch.cuda.synchronize()
    s1 = torch.cuda.memory_stats()
    for key in ("allocation.all.allocated", "allocation.all.freed", "segment.all.allocated",
                "allocated_bytes.all.current"):
        assert s1[key] == s0[key], f"{key}: {s0[key]} -> {s1[key]}"


def test_graph_decode_host_to_device_is_plan_metadata_only(graph_engine):
    """In the graph path the only host->device traffic per step is FlashInfer's plan(): the
    page count, last-page length and split-KV work partition, copied asynchronously into the
    fixed buffers the captured attention kernels read (4 copies, measured; the scheme vLLM and
    SGLang use). The token itself never leaves the GPU."""
    model, cache = graph_engine
    prompt = list(range(1000, 1023))
    graph = _graph_ready(model, cache, prompt)
    pos = len(prompt)
    graph.step(pos + 1)
    pos += 1
    steps = 10
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            graph.step(pos + 1)
            int(graph.ids)
            pos += 1
    h2d = sum(e.count for e in prof.key_averages() if "HtoD" in e.key)
    assert h2d == 4 * steps, f"{h2d} host->device copies in {steps} steps"


def test_graph_decode_equals_eager_decode(graph_engine):
    """Same prompt, eager decode (single_decode kernel) vs graph replay (paged decode kernel):
    below ~500 positions FlashInfer does not split the KV range and both kernels sum in the
    same order, so every step's logits are bit-identical (longer contexts: split-KV merge,
    <= 2e-3 attention difference, covered by the engine-vs-reference tests)."""
    model, cache = graph_engine
    prompt = list(range(2000, 2040))
    model.engine = EngineConfig()
    g = generate(model, cache, prompt, 40, set(), ignore_eos=True, keep_logits=True)
    model.engine = EngineConfig(cuda_graph=False)
    try:
        e = generate(model, cache, prompt, 40, set(), ignore_eos=True, keep_logits=True)
    finally:
        model.engine = EngineConfig()
    assert g.tokens == e.tokens
    for i, (a, b) in enumerate(zip(g.step_logits, e.step_logits)):
        assert torch.equal(a, b), f"step {i}"
