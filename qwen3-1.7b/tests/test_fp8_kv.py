"""Phase 6, sub-step 4: the FP8 (E4M3) KV cache.

  * the fused Triton QK-Norm + RoPE kernel writes exactly the bytes of the torch cast
    (to_kv_dtype: saturate to +-448, round to nearest even), including values beyond 448;
  * FlashInfer's paged decode and prefill kernels on an E4M3 cache, through our runner's
    BatchAttention, match fp32 attention over the same E4M3 values. Bound (fixed before
    measuring): |out - ref| <= 2^-8 * (|ref| + sum_j p_j |v_j|) + 2^-14, i.e. one bf16 rounding of
    the output plus one 16-bit rounding of the probabilities p_j before they multiply V;
  * the engine with an FP8 cache: twice the KV blocks for the same budget, graph == eager bit
    for bit, every block returned, batch-invariant mode refused;
  * end to end against the bf16 cache: KL and top-1 agreement are reported (the quality
    measurement is sub-step 6).
"""

from __future__ import annotations

import gc

import pytest
import torch

import qengine  # noqa: F401  (before flashinfer: the JIT uses the venv's CUDA)
from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks, bytes_per_block, to_kv_dtype
from qengine.config import EngineConfig
from qengine.engine.model_runner import ModelRunner, StepRequest
from qengine.model.qwen3 import build_model

FP8 = torch.float8_e4m3fn
M06 = "models/Qwen3-0.6B"

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def test_to_kv_dtype_saturates_instead_of_nan():
    x = torch.tensor([0.0, 1.0, -3.3, 447.9, 449.0, 1e4, -1e4], device="cuda", dtype=torch.bfloat16)
    y = to_kv_dtype(x, FP8).float()
    assert not y.isnan().any()
    assert y[4] == 448 and y[5] == 448 and y[6] == -448
    assert torch.equal(to_kv_dtype(x, torch.bfloat16), x)   # a bf16 cache is untouched


@pytest.mark.parametrize("Hq,Hkv", [(16, 8), (32, 8)])          # Qwen3-0.6B/1.7B and Qwen3-4B
def test_triton_kv_write_is_bit_identical_to_torch_cast(Hq, Hkv):
    from qengine.kernels.qk_norm_rope import qk_norm_rope_

    torch.manual_seed(0)
    D, T, slots = 128, 37, 64
    qkv = (torch.randn(T, (Hq + 2 * Hkv) * D, device="cuda") * 40).to(torch.bfloat16)
    qkv[:, (Hq + Hkv) * D:][:, ::17] *= 30           # some V values beyond 448: saturation
    qw = torch.rand(D, device="cuda").to(torch.bfloat16) + 0.5
    kw = (torch.rand(D, device="cuda") * 300).to(torch.bfloat16)  # RMS-normed K x up to 300: beyond 448
    pos = torch.randperm(slots, device="cuda")[:T]
    ang = torch.randn(T, D, device="cuda")
    cos, sin = ang.cos().to(torch.bfloat16), ang.sin().to(torch.bfloat16)
    kc8 = torch.zeros(slots, Hkv, D, device="cuda", dtype=FP8)
    vc8 = torch.zeros_like(kc8)
    kc16 = torch.zeros(slots, Hkv, D, device="cuda", dtype=torch.bfloat16)
    vc16 = torch.zeros_like(kc16)
    a, b = qkv.clone(), qkv.clone()
    qk_norm_rope_(a, qw, kw, cos, sin, Hq, Hkv, 1e-6, kc8, vc8, pos)
    qk_norm_rope_(b, qw, kw, cos, sin, Hq, Hkv, 1e-6, kc16, vc16, pos)
    assert torch.equal(a, b)                       # q/k in qkv do not depend on the cache dtype
    assert kc16.float().abs().max() > 448 and vc16.float().abs().max() > 448   # the test reaches saturation
    assert torch.equal(kc8.view(torch.uint8), to_kv_dtype(kc16, FP8).view(torch.uint8))
    assert torch.equal(vc8.view(torch.uint8), to_kv_dtype(vc16, FP8).view(torch.uint8))


def _reference_attention(cache, layer, reqs_q, lens, tables, scale):
    """fp32 attention over the cache's stored (E4M3) values, causal for the query rows of each
    request; also returns sum_j p_j |v_j| for the bound."""
    k, v = cache.paged(layer)
    outs, mags = [], []
    rep = cache.num_q_heads // cache.num_kv_heads
    for q, n, blocks in zip(reqs_q, lens, tables):
        K = k[blocks].reshape(-1, cache.num_kv_heads, cache.head_dim)[:n].float().repeat_interleave(rep, 1)
        V = v[blocks].reshape(-1, cache.num_kv_heads, cache.head_dim)[:n].float().repeat_interleave(rep, 1)
        m = q.shape[0]
        s = torch.einsum("mhd,nhd->hmn", q.float(), K) * scale
        future = torch.arange(n, device="cuda")[None, :] > torch.arange(n - m, n, device="cuda")[:, None]
        p = s.masked_fill(future[None], float("-inf")).softmax(-1)
        outs.append(torch.einsum("hmn,nhd->mhd", p, V))
        mags.append(torch.einsum("hmn,nhd->mhd", p, V.abs()))
    return torch.cat(outs), torch.cat(mags)


@pytest.fixture(scope="module")
def model06():
    model, _ = build_model(M06, "cuda", torch.bfloat16, engine=EngineConfig())
    yield model
    del model
    _free()


@torch.no_grad()
def test_fp8_cache_attention_matches_fp32_reference(model06):
    from qengine.engine.model_runner import BatchAttention

    torch.manual_seed(1)
    cfg = model06.cfg
    cache = PagedKVCache(cfg, 64, "cuda", torch.bfloat16, kv_dtype=FP8)
    cache.k.copy_(to_kv_dtype(torch.randn(cache.k.shape, device="cuda") * 4, FP8))
    cache.v.copy_(to_kv_dtype(torch.randn(cache.v.shape, device="cuda"), FP8))
    runner = ModelRunner(model06, cache, cuda_graph=False)
    # 2 decode requests (1 query each) then 2 prefill chunks (several queries), like a mixed step
    lens, q_rows = [45, 200, 31, 150], [1, 1, 31, 20]
    seqs = []
    for n in lens:
        s = SequenceBlocks()
        s.grow(cache.pool, n)
        seqs.append(s)
    reqs = [StepRequest(s, [1] * m, n - m) for s, n, m in zip(seqs, lens, q_rows)]
    # The runner plans FlashInfer exactly as in serving, then calls the model with the step's
    # BatchAttention; a stand-in model keeps that batch (and leaves the random cache unchanged).
    seen = {}

    def stand_in(input_ids, positions, batch, logits_indices):
        seen["batch"] = batch
        return torch.zeros(logits_indices.shape[0], cfg.vocab_size, device="cuda")

    runner.model = stand_in
    runner.forward(reqs)
    batch = seen["batch"]
    assert isinstance(batch, BatchAttention) and batch.num_decode == 2
    q = (torch.randn(sum(q_rows), cfg.num_attention_heads, cfg.head_dim, device="cuda")).to(torch.bfloat16)
    try:
        for layer in (0, cfg.num_hidden_layers - 1):
            out = batch.attend(layer, q).float()
            splits = torch.tensor([0] + q_rows).cumsum(0).tolist()
            ref, mag = _reference_attention(cache, layer, [q[a:b] for a, b in zip(splits, splits[1:])], lens,
                                            [s.block_ids() for s in seqs], runner.scale)
            excess = ((out - ref).abs() - (2.0**-8 * (ref.abs() + mag) + 2.0**-14)).max().item()
            print(f"\nlayer {layer}: max |err| {(out - ref).abs().max():.2e}, worst excess over the bound {excess:.2e}")
            assert excess <= 0
    finally:
        for s in seqs:
            s.free(cache.pool)
    del runner, cache
    _free()


def test_fp8_cache_halves_bytes_per_block_and_doubles_the_budgeted_blocks(model06):
    from qengine.cache.paged_kv_cache import kv_budget

    cfg = model06.cfg
    assert bytes_per_block(cfg, torch.bfloat16) == 2 * bytes_per_block(cfg, FP8)
    gib = 2**30
    args = (model06, 8 * gib, 3 * gib, 0, 0, 0, 0, 0.9)    # the same memory picture for both
    bf16, fp8 = kv_budget(*args), kv_budget(*args, kv_dtype=FP8)
    assert fp8["num_blocks"] in (2 * bf16["num_blocks"], 2 * bf16["num_blocks"] + 1)


@torch.no_grad()
def test_fp8_cache_graph_decode_equals_eager(model06):
    cache = PagedKVCache(model06.cfg, 300, "cuda", torch.bfloat16, kv_dtype=FP8)
    eager = ModelRunner(model06, cache, cuda_graph=False)
    graph = ModelRunner(model06, cache, cuda_graph=True)
    seqs, lens = [], []
    for i in range(11):                                    # bucket 16: 5 padded rows
        prompt = [1000 + 7 * i + j for j in range(5 + 9 * i)]
        s = SequenceBlocks()
        s.grow(cache.pool, len(prompt) + 4)
        eager.forward([StepRequest(s, prompt, 0)])
        seqs.append(s)
        lens.append(len(prompt))
    reqs = [StepRequest(s, [700 + i], n) for i, (s, n) in enumerate(zip(seqs, lens))]
    try:
        out_g = graph.forward(reqs).clone()
        dummy = SequenceBlocks()
        dummy.blocks = [cache.pool.null_block]
        out_e = eager.forward(reqs + [StepRequest(dummy, [0], 0) for _ in range(16 - 11)])[:11].clone()
    finally:
        for s in seqs:
            s.free(cache.pool)
    assert torch.equal(out_e, out_g)
    assert cache.pool.num_free == cache.pool.num_blocks
    del eager, graph, cache
    _free()


def test_fp8_cache_refused_in_batch_invariant_mode():
    from qengine.engine.llm_engine import LLMEngine

    class FakeModel:                                       # LLMEngine refuses before touching the model
        engine = EngineConfig(batch_invariant=True)
        model = type("M", (), {"embed_tokens": type("E", (), {"weight": torch.empty(1, dtype=torch.bfloat16)})()})()

        def parameters(self):
            yield torch.empty(1, device="cuda")

    with pytest.raises(ValueError, match="batch_invariant"):
        LLMEngine(FakeModel(), kv_cache_dtype=FP8)


@torch.no_grad()
def test_fp8_cache_end_to_end_vs_bf16_cache_reported(model06):
    """Teacher-forced: the same 400-token text through the engine with each cache; KL(bf16 || fp8)
    and top-1 agreement of the next-token distributions, reported (judged in sub-step 6)."""
    from tests.fp8_reference import mean_kl

    torch.manual_seed(0)
    ids = torch.randint(0, 151643, (400,)).tolist()
    logits = {}
    for name, kvd in (("bf16", None), ("fp8", FP8)):
        cache = PagedKVCache(model06.cfg, 40, "cuda", torch.bfloat16, kv_dtype=kvd)
        runner = ModelRunner(model06, cache, cuda_graph=False)
        s = SequenceBlocks()
        s.grow(cache.pool, len(ids))
        rows = [runner.forward([StepRequest(s, ids[:200], 0)], all_logits=True)]   # 200-token prefill...
        rows += [runner.forward([StepRequest(s, [t], 200 + i)]) for i, t in enumerate(ids[200:399])]  # ...decodes
        logits[name] = torch.cat(rows).float().cpu()
        s.free(cache.pool)
        del runner, cache
        _free()
    b, f = logits["bf16"], logits["fp8"]
    kl, top1 = mean_kl(b, f), (b.argmax(-1) == f.argmax(-1)).float().mean().item()
    print(f"\nQwen3-0.6B, 399 positions: KL(bf16 KV || fp8 KV) {kl:.3e}  top-1 agreement {top1:.4f}")
    assert torch.isfinite(f).all()
