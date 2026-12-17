"""Batched model runner on the paged KV cache (phase 3, sub-step 2).

Criteria (docs/phase-3-plan.md section 6, default mode):
  * bs=1 through the runner vs the phase 2 engine: same greedy tokens, or the first divergence is
    a near-tie by the phase 2 "engine" rule (reference = the phase 2 run).
  * 4 requests together, prompts prefilled in chunks (16 and 100 tokens, so decode and prefill
    tokens share steps) vs each request alone through the runner: same tokens, or a near-tie by
    the "same_engine" rule (phase 3 change log, sub-step 2: both sides are the same engine, the
    budget is either side's bf16 error).
  * Teacher-forced accuracy inside a batch, mean error vs HF fp32 not above the phase 1 reference
    model's on the same positions: prefill (a ~1000-token prompt in chunks of 256 next to 3 other
    prefills) and decode (a 200-token answer fed one token per step next to 3 other decodes).
    These catch a batched-path bug that the same_engine rule alone would let through.
"""

import gc

import pytest
import torch

from qengine.cache.kv_cache import KVCache
from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks
from qengine.config import EngineConfig
from qengine.engine.batch_generate import generate_batch
from qengine.engine.generate import generate
from qengine.engine.model_runner import ModelRunner, StepRequest
from qengine.model.compare import (
    first_divergence, hf_fp32_last_logits, hf_fp32_topk_all_positions, near_tie_verdict, per_position_error,
)
from qengine.model.qwen3 import build_model
from qengine.tokenizer import Qwen3Tokenizer

M17 = "models/Qwen3-1.7B"
NAMES = ["one_token", "chat_short", "chat_thinking", "long_doc"]
CHUNKS = [16, 100]


def _free():
    gc.collect()
    torch.cuda.empty_cache()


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


def _teacher_forced_in_batch(runner, prompts, doc_key, chunk):
    """Prefill all prompts together in chunks; collect the logits of EVERY doc position."""
    seqs = {k: SequenceBlocks() for k in prompts}
    done = dict.fromkeys(prompts, 0)
    doc_logits = []
    while any(done[k] < len(p) for k, p in prompts.items()):
        reqs, keys = [], []
        for k, p in prompts.items():
            if done[k] < len(p):
                n = min(chunk, len(p) - done[k])
                seqs[k].grow(runner.cache.pool, done[k] + n)
                reqs.append(StepRequest(seqs[k], p[done[k]:done[k] + n], done[k]))
                keys.append(k)
        logits = runner.forward(reqs, all_logits=True)  # rows: decodes first, then prefills in order
        order = sorted(range(len(reqs)), key=lambda i: len(reqs[i].tokens) != 1)
        row = 0
        for i in order:
            n = len(reqs[i].tokens)
            if keys[i] == doc_key:
                doc_logits.append(logits[row:row + n].cpu())
            row += n
        for r, k in zip(reqs, keys):
            done[k] += len(r.tokens)
    for s in seqs.values():
        s.free(runner.cache.pool)
    return torch.cat(doc_logits)


def _teacher_forced_decode_in_batch(runner, prompts, answers, key):
    """Each prompt prefilled alone, then its answer fed one token per step, all requests decoding
    together. Returns the logits of `key` at every decode step (row i predicts answer[i + 1])."""
    pool = runner.cache.pool
    seqs = {k: SequenceBlocks() for k in prompts}
    for k, p in prompts.items():
        seqs[k].grow(pool, len(p))
        runner.forward([StepRequest(seqs[k], p, 0)])
    rows = []
    for i in range(len(answers[key]) - 1):
        reqs, keys = [], []
        for k, p in prompts.items():
            if i < len(answers[k]) - 1:  # a shorter answer simply leaves the batch
                seqs[k].grow(pool, len(p) + i + 1)
                reqs.append(StepRequest(seqs[k], [answers[k][i]], len(p) + i))
                keys.append(k)
        rows.append(runner.forward(reqs)[keys.index(key)].cpu())
    for sq in seqs.values():
        sq.free(pool)
    return torch.stack(rows)


@pytest.fixture(scope="module")
def runs():
    tok = Qwen3Tokenizer(M17)
    prompts = _prompts(tok)
    lengths = {k: 50 for k in NAMES} | {"chat_thinking": 200}
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig())
    kv = KVCache(model.cfg, 2048, "cuda", torch.bfloat16)
    phase2 = {k: generate(model, kv, prompts[k], lengths[k], tok.eos_token_ids, keep_logits=True) for k in NAMES}
    del kv
    cache = PagedKVCache(model.cfg, 400, "cuda", torch.bfloat16)
    runner = ModelRunner(model, cache)
    alone = {k: generate_batch(runner, [prompts[k]], lengths[k], tok.eos_token_ids, keep_logits=True)[0]
             for k in NAMES}
    together = {}
    for c in CHUNKS:
        # one max length for the batch; each result is cut to its own length below
        res = generate_batch(runner, [prompts[k] for k in NAMES], max(lengths.values()), tok.eos_token_ids,
                             chunk_size=c, keep_logits=True)
        together[c] = {k: r for k, r in zip(NAMES, res)}
        for k in NAMES:
            r = together[c][k]
            r.tokens, r.step_logits = r.tokens[:lengths[k]], r.step_logits[:lengths[k]]
    doc_logits = _teacher_forced_in_batch(runner, prompts, "long_doc", chunk=256)
    dec_key = "chat_thinking"
    dec_logits = _teacher_forced_decode_in_batch(runner, prompts, {k: alone[k].tokens for k in NAMES}, dec_key)
    dec_ids = prompts[dec_key] + alone[dec_key].tokens
    free_after = cache.pool.num_free == cache.pool.num_blocks
    del runner, cache, model
    _free()
    # reference-model accuracy on the same prompt (phase 1 model, one full forward)
    ref_model, _ = build_model(M17, "cuda", torch.bfloat16)
    ref_doc_logits = ref_model(torch.tensor(prompts["long_doc"], device="cuda")).cpu()
    ref_dec_logits = ref_model(torch.tensor(dec_ids, device="cuda")).cpu()
    del ref_model
    _free()
    # HF fp32 at every divergence (one batch of prefixes) and the top-50 at every doc position
    pairs = [("p2", k, alone[k], phase2[k]) for k in NAMES]
    pairs += [(f"c{c}", k, together[c][k], alone[k]) for c in CHUNKS for k in NAMES]
    need = [(tag, k, first_divergence(a.tokens, b.tokens)) for tag, k, a, b in pairs]
    need = [(tag, k, f) for tag, k, f in need if f is not None]
    ref_runs = {("p2", k): phase2[k] for k in NAMES} | {(f"c{c}", k): alone[k] for c in CHUNKS for k in NAMES}
    prefixes = [prompts[k] + ref_runs[(tag, k)].tokens[:f] for tag, k, f in need]
    fp32 = dict(zip([(tag, k) for tag, k, _ in need], hf_fp32_last_logits(M17, prefixes))) if need else {}
    top_idx, top_val = hf_fp32_topk_all_positions(M17, prompts["long_doc"])
    eng_err = per_position_error(doc_logits.cuda(), top_idx, top_val)
    ref_err = per_position_error(ref_doc_logits.cuda(), top_idx, top_val)
    # decode positions: logits after the token at position L + i (i = 0 .. n-1), as in one
    # full forward over prompt + answer, rows L .. L + n - 1
    top_idx, top_val = hf_fp32_topk_all_positions(M17, dec_ids)
    L, n = len(prompts[dec_key]), dec_logits.shape[0]
    rows = slice(L, L + n)
    dec_err = per_position_error(dec_logits.cuda(), top_idx[rows], top_val[rows])
    ref_dec_err = per_position_error(ref_dec_logits[rows].cuda(), top_idx[rows], top_val[rows])
    _free()
    return {"phase2": phase2, "alone": alone, "together": together, "fp32": fp32,
            "eng_err": eng_err, "ref_err": ref_err, "dec_err": dec_err, "ref_dec_err": ref_dec_err,
            "free_after": free_after}


def _check(a, b, fp32, label, rule):
    first = first_divergence(a.tokens, b.tokens)
    if first is None:
        assert a.tokens == b.tokens
        print(f"{label}: identical ({len(a.tokens)} tokens)")
        return
    v = near_tie_verdict(first, a.tokens[first], b.tokens[first], a.step_logits[first], b.step_logits[first],
                         fp32, rule=rule)
    print(f"{label}: {v}")
    assert v.ok


@pytest.mark.parametrize("prompt", NAMES)
def test_runner_bs1_matches_phase2_engine(runs, prompt):
    _check(runs["alone"][prompt], runs["phase2"][prompt], runs["fp32"].get(("p2", prompt)), f"bs1 vs phase2 {prompt}",
           "engine")


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("prompt", NAMES)
def test_batched_chunked_matches_alone(runs, prompt, chunk):
    _check(runs["together"][chunk][prompt], runs["alone"][prompt], runs["fp32"].get((f"c{chunk}", prompt)),
           f"4 together, chunk {chunk}, {prompt}", "same_engine")


def test_batched_teacher_forced_accuracy(runs):
    e, r = runs["eng_err"], runs["ref_err"]
    print(f"\n{len(e)} positions (chunks of 256, batched with 3 other prompts): mean |bf16 - fp32| over the "
          f"fp32 top-50: reference {r.mean():.4f}, runner {e.mean():.4f}")
    assert e.mean() <= r.mean()


def test_batched_teacher_forced_decode_accuracy(runs):
    e, r = runs["dec_err"], runs["ref_dec_err"]
    print(f"\n{len(e)} decode positions (next to 3 other decoding requests): mean |bf16 - fp32| over the "
          f"fp32 top-50: reference {r.mean():.4f}, runner {e.mean():.4f}")
    assert e.mean() <= r.mean()


def test_all_blocks_returned(runs):
    assert runs["free_after"]


def test_runner_input_errors():
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig())
    cache = PagedKVCache(model.cfg, 8, "cuda", torch.bfloat16)
    runner = ModelRunner(model, cache, max_batched_tokens=32)
    seq = SequenceBlocks()
    with pytest.raises(ValueError, match="allocated"):  # blocks not grown for the new positions
        runner.forward([StepRequest(seq, [1, 2, 3], 0)])
    seq.grow(cache.pool, 40)
    with pytest.raises(ValueError, match="max_batched_tokens"):
        runner.forward([StepRequest(seq, list(range(40)), 0)])
    seq.free(cache.pool)
    del runner, cache, model
    _free()
