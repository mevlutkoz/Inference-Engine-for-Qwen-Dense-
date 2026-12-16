"""The engine model (KV cache + every enabled EngineConfig optimization) vs the phase 1
reference model (engine=None, mirrors HF). Started in phase 2 sub-step 1 (KV cache); every
later sub-step re-runs it with the new default EngineConfig.

Tolerances (fixed in docs/phase-2-plan.md):
  * 0.6B fp32 (TF32 off): cached decode logits vs full recompute: max abs diff <= 1e-3,
    argmax identical at every step. Prefill through the cache is bit-identical.
  * 1.7B bf16: greedy vs the phase 1 reference loop: identical, or the first divergence is a
    near-tie by the phase 1 rule (bf16 gap <= 1 step AND fp32 gap < measured bf16 error).
"""

import gc

import pytest
import torch

from qengine.cache.kv_cache import KVCache
from qengine.config import EngineConfig, Qwen3Config
from qengine.engine.generate import generate
from qengine.engine.naive_generate import greedy_generate
from qengine.model.compare import (
    first_divergence, hf_fp32_last_logits, hf_fp32_topk_all_positions, near_tie_verdict, per_position_error,
    strict_fp32,
)
from qengine.model.qwen3 import build_model, causal_attention
from qengine.tokenizer import Qwen3Tokenizer

M06, M17 = "models/Qwen3-0.6B", "models/Qwen3-1.7B"


def _free():
    gc.collect()
    torch.cuda.empty_cache()


# ---------------- unit tests ----------------

def test_cache_size_is_112_kib_per_token():
    cfg = Qwen3Config.from_model_dir(M17)
    c = KVCache(cfg, 4096, "cuda", torch.bfloat16)
    assert c.nbytes == 4096 * 112 * 1024
    assert c.k.shape == (28, 4096, 8, 128)


def test_store_get_and_overflow():
    cfg = Qwen3Config.from_model_dir(M06)
    c = KVCache(cfg, 8, "cuda", torch.float32)
    k = torch.randn(3, cfg.num_key_value_heads, cfg.head_dim, device="cuda")
    c.store(5, 2, k, -k)
    kk, vv = c.get(5, 5)
    assert torch.equal(kk[2:5], k) and torch.equal(vv[2:5], -k)
    assert kk.is_contiguous()  # NHD block, ready for FlashInfer
    with pytest.raises(ValueError, match="full"):
        c.store(0, 6, k, k)


def test_offset_causal_mask():
    # One query at the end (decode) == the last row of full causal attention.
    g = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(9, 4, 16, device="cuda", generator=g)
    k = torch.randn(9, 2, 16, device="cuda", generator=g)
    v = torch.randn(9, 2, 16, device="cuda", generator=g)
    with strict_fp32():
        full = causal_attention(q, k, v, 0.25)
        last = causal_attention(q[-1:], k, v, 0.25)
        tail = causal_attention(q[-3:], k, v, 0.25)  # chunk of 3 at the end
    torch.testing.assert_close(last, full[-1:], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(tail, full[-3:], rtol=1e-5, atol=1e-6)


# ---------------- 0.6B fp32: cached logits vs full recompute ----------------

@pytest.fixture(scope="module")
def tok():
    return Qwen3Tokenizer(M17)


def _prompts(tok):
    doc = tok.decode(tok.encode(open("CLAUDE.md").read())[:950])
    return {
        "one_token": tok.encode("The"),
        "chat_short": tok.encode_chat(
            [{"role": "user", "content": "Türkiye'nin başkenti neresidir? Kısaca açıkla."}], enable_thinking=False),
        "chat_thinking": tok.encode_chat([{"role": "user", "content": "What is a KV cache in LLM inference?"}]),
        "long_doc": tok.encode_chat(
            [{"role": "user", "content": doc + "\n\nSummarize the text above in three sentences."}],
            enable_thinking=False),
    }


@pytest.mark.parametrize("prompt", ["one_token", "chat_short", "long_doc"])
def test_fp32_cached_logits_match_recompute(tok, prompt):
    ids = _prompts(tok)[prompt]
    steps = 30
    with strict_fp32():
        # FlashInfer has no fp32 kernels: the fp32 check runs every other engine option with
        # the torch attention backend; FlashInfer is covered in bf16 below and in test_attention_backends.
        model, _ = build_model(M06, "cuda", torch.float32, engine=EngineConfig(attention_backend="torch", cuda_graph=False))
        reference, _ = build_model(M06, "cuda", torch.float32)  # 0.6B fp32: both fit (2 x 2.4 GB)
        cache = KVCache(model.cfg, 2048, "cuda", torch.float32)
        res = generate(model, cache, ids, steps, tok.eos_token_ids, ignore_eos=True, keep_logits=True)
        with torch.no_grad():
            worst = 0.0
            for i in range(steps):  # step 0 = prefill
                seq = torch.tensor(ids + res.tokens[:i], device="cuda")
                ref = reference(seq, last_only=True)[0].float().cpu()
                diff = (res.step_logits[i] - ref).abs().max().item()
                worst = max(worst, diff)
                assert diff <= 1e-3, f"step {i}: {diff}"
                assert res.step_logits[i].argmax() == ref.argmax(), f"step {i}"
    print(f"\n{prompt}: worst cached-vs-recompute logit diff over {steps} steps = {worst:.2e}")
    del model, reference, cache
    _free()


# ---------------- 1.7B bf16: greedy vs the phase 1 reference ----------------

@pytest.fixture(scope="module")
def bf16_runs(tok):
    prompts = _prompts(tok)
    lengths = {k: 50 for k in prompts} | {"chat_thinking": 200}
    # Engine and reference loaded one after another (2 x 3.4 GB + cache would be too tight).
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig())
    cache = KVCache(model.cfg, 4096, "cuda", torch.bfloat16)
    torch.cuda.reset_peak_memory_stats()
    cached = {k: generate(model, cache, p, lengths[k], tok.eos_token_ids, keep_logits=True) for k, p in prompts.items()}
    peak = torch.cuda.max_memory_allocated()
    del model, cache
    _free()
    model, _ = build_model(M17, "cuda", torch.bfloat16)
    ref = {k: greedy_generate(model, p, lengths[k], tok.eos_token_ids, keep_logits=True) for k, p in prompts.items()}
    del model
    _free()
    print(f"\npeak VRAM (cached runs) {peak / 2**30:.2f} GiB")
    keys = [k for k in prompts if first_divergence(cached[k].tokens, ref[k].tokens) is not None]
    prefixes = [prompts[k] + ref[k].tokens[: first_divergence(cached[k].tokens, ref[k].tokens)] for k in keys]
    fp32 = dict(zip(keys, hf_fp32_last_logits(M17, prefixes))) if keys else {}
    return cached, ref, fp32


@pytest.mark.parametrize("prompt", ["one_token", "chat_short", "chat_thinking", "long_doc"])
def test_bf16_greedy_matches_reference(bf16_runs, prompt):
    cached, ref, fp32 = bf16_runs
    a, b = cached[prompt], ref[prompt]
    first = first_divergence(a.tokens, b.tokens)
    if first is None:
        assert a.tokens == b.tokens
        print(f"{prompt}: identical ({len(a.tokens)} tokens)")
        return
    v = near_tie_verdict(first, a.tokens[first], b.tokens[first], a.step_logits[first], b.step_logits[first], fp32[prompt], rule="engine")
    print(f"{prompt}: {v}")
    assert v.ok


def test_bf16_engine_not_noisier_than_reference(tok):
    """Average accuracy over every position of the ~1000-token prompt (teacher forced, one
    prefill): the engine's bf16 error vs HF fp32 must not exceed the phase 1 reference's.

    This is the "engine" rule's accuracy half (phase 2 change log, sub-step 5b). A comparison at
    a single position is a coin flip when both sides are equally accurate; over ~1000 positions
    it is not. Measured: reference 0.265, engine 0.187 (FlashInfer skips one bf16 rounding of
    the attention probabilities); an eps x100 bug in the fused norm gives 0.292 and fails.
    """
    ids = _prompts(tok)["long_doc"]
    top_idx, top_val = hf_fp32_topk_all_positions(M17, ids)  # alone on the GPU (6.4 GiB)
    x = torch.tensor(ids, device="cuda")

    model, _ = build_model(M17, "cuda", torch.bfloat16)
    ref_err = per_position_error(model(x), top_idx, top_val)
    del model
    _free()

    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig())
    cache = KVCache(model.cfg, 2048, "cuda", torch.bfloat16)
    model.model.rotary_emb.precompute(2048, torch.bfloat16)
    eng_err = per_position_error(model(x, kv_cache=cache, start_pos=0), top_idx, top_val)
    del model, cache
    _free()

    print(f"\n{len(ids)} positions, mean |bf16 - fp32| over the fp32 top-50: reference "
          f"{ref_err.mean():.4f}, engine {eng_err.mean():.4f} ({eng_err.mean() / ref_err.mean():.3f}x); "
          f"max: reference {ref_err.max():.4f}, engine {eng_err.max():.4f}")
    assert eng_err.mean() <= ref_err.mean()
