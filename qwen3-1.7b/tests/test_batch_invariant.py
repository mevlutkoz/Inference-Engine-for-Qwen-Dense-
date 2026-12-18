"""Batch-invariant mode end to end (phase 3, sub-step 6; EngineConfig(batch_invariant=True)).

Criterion (docs/phase-3-plan.md section 6): BIT-IDENTICAL tokens AND logits for every request,
whatever the batch: no near-tie rule here. Compared with each request run alone:
  * staggered arrivals, token budget 256 (chunked prefill mixed with decodes, eager mixed steps
    and graph-replayed decode steps of several bucket sizes);
  * preemption stress (recompute: a token first computed in decode is recomputed in a prefill);
  * prefix-cache hits (a document's K/V computed by another request);
  * teacher-forced logits of a ~1000-token prompt: one prefill vs chunks of 256 next to other
    prompts vs one token per step.
Accuracy guard: the mode must not be less accurate than the phase 1 reference model
(teacher-forced, mean error over the fp32 top-50, the same check as tests/test_model_runner.py).
"""

import gc

import pytest
import torch

from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks
from qengine.config import EngineConfig
from qengine.engine.llm_engine import LLMEngine
from qengine.engine.model_runner import ModelRunner, StepRequest
from qengine.engine.request import SamplingParams
from qengine.model.compare import hf_fp32_topk_all_positions, per_position_error
from qengine.model.qwen3 import build_model
from qengine.tokenizer import Qwen3Tokenizer
from test_engine import ARRIVAL, _prompts

M17 = "models/Qwen3-1.7B"
NEW = 40


def _params():
    return SamplingParams(max_new_tokens=NEW, ignore_eos=True, keep_logits=True)


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _teacher_forced(runner, prompt, chunk, others=()):
    """Logits of every position of `prompt`, prefilled in chunks of `chunk` tokens, with the
    `others` prompts prefilled in the same steps (rows of other requests are dropped)."""
    pool = runner.cache.pool
    prompts = [prompt, *others]
    seqs = [SequenceBlocks() for _ in prompts]
    done = [0] * len(prompts)
    rows = []
    while done[0] < len(prompt):
        reqs, idx = [], []
        for i, p in enumerate(prompts):
            if done[i] < len(p):
                n = min(chunk, len(p) - done[i])
                seqs[i].grow(pool, done[i] + n)
                reqs.append(StepRequest(seqs[i], p[done[i]:done[i] + n], done[i]))
                idx.append(i)
        logits = runner.forward(reqs, all_logits=True)
        order = sorted(range(len(reqs)), key=lambda j: len(reqs[j].tokens) != 1)
        row = 0
        for j in order:
            n = len(reqs[j].tokens)
            if idx[j] == 0:
                rows.append(logits[row:row + n].float().cpu())
            row += n
        for r, i in zip(reqs, idx):
            done[i] += len(r.tokens)
    for s in seqs:
        s.free(pool)
    return torch.cat(rows)


@pytest.fixture(scope="module")
def runs():
    tok = Qwen3Tokenizer(M17)
    prompts = _prompts(tok)
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=True))
    out = {}
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=400, enable_prefix_caching=False)
    out["alone"] = {k: eng.generate([p], _params())[0] for k, p in prompts.items()}
    del eng
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=400, max_batched_tokens=256)
    stag, step = {}, 0
    while len(stag) < len(prompts) or eng.has_unfinished():
        for k in prompts:
            if ARRIVAL[k] == step and k not in stag:
                stag[k] = eng.add_request(prompts[k], _params())
        if eng.has_unfinished():
            eng.step()
        step += 1
    out["stag"] = stag
    del eng
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=1 + 80, max_batched_tokens=512)
    out["pre"] = dict(zip(prompts, eng.generate(list(prompts.values()), _params())))
    out["preemptions"] = eng.scheduler.num_preemptions
    del eng
    # prefix cache: the long document with 3 other questions, after a first request cached it
    doc = tok.decode(tok.encode(open("CLAUDE.md").read())[:950])
    qs = [tok.encode_chat([{"role": "user", "content": doc + f"\n\nQuestion {i}: name one rule."}],
                          enable_thinking=False) for i in range(4)]
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=400, enable_prefix_caching=False)
    out["prefix_alone"] = [eng.generate([q], _params())[0] for q in qs]
    del eng
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=400)
    first = eng.generate(qs[:1], _params())
    out["prefix_cached"] = first + eng.generate(qs[1:], _params())
    out["prefix_hits"] = eng.scheduler.prefix_hit_tokens
    del eng
    # teacher-forced logits of the long prompt, three ways
    cache = PagedKVCache(model.cfg, 400, "cuda", torch.bfloat16)
    runner = ModelRunner(model, cache, cuda_graph=False)
    p = prompts["long_doc"]
    others = [prompts[k] for k in ("chat_short", "chat_thinking", "haiku")]
    out["tf_whole"] = _teacher_forced(runner, p, len(p))
    out["tf_chunked"] = _teacher_forced(runner, p, 256, others)
    out["tf_tokens"] = _teacher_forced(runner, p, 1, others)
    out["free"] = cache.pool.num_free == cache.pool.num_blocks
    del runner, cache, model
    _free()
    ref_model, _ = build_model(M17, "cuda", torch.bfloat16)
    ref_logits = ref_model(torch.tensor(p, device="cuda")).float().cpu()
    del ref_model
    _free()
    top_idx, top_val = hf_fp32_topk_all_positions(M17, p)
    out["bi_err"] = per_position_error(out["tf_whole"].cuda(), top_idx, top_val)
    out["ref_err"] = per_position_error(ref_logits.cuda(), top_idx, top_val)
    _free()
    return out


def _same(a, b, label):
    assert a.output_ids == b.output_ids, label
    assert len(a.step_logits) == len(b.step_logits) == NEW
    for i, (x, y) in enumerate(zip(a.step_logits, b.step_logits)):
        assert torch.equal(x, y), f"{label}: logits differ at step {i}"


@pytest.mark.parametrize("case", ["stag", "pre"])
def test_engine_bit_identical_to_alone(runs, case):
    for k, r in runs[case].items():
        _same(r, runs["alone"][k], f"{case} {k}")
    if case == "pre":
        assert runs["preemptions"] > 0


def test_prefix_cache_hits_bit_identical(runs):
    assert runs["prefix_hits"] > 0
    for i, (a, b) in enumerate(zip(runs["prefix_cached"], runs["prefix_alone"])):
        _same(a, b, f"prefix request {i}")


def test_teacher_forced_logits_bit_identical(runs):
    w = runs["tf_whole"]
    assert torch.equal(runs["tf_chunked"], w)   # chunks of 256 next to 3 other prefills
    assert torch.equal(runs["tf_tokens"], w)    # one token per step, i.e. as decode steps
    assert runs["free"]


def test_batch_invariant_accuracy(runs):
    e, r = runs["bi_err"], runs["ref_err"]
    print(f"\n{len(e)} positions: mean |bf16 - fp32| over the fp32 top-50: reference {r.mean():.4f}, "
          f"batch-invariant {e.mean():.4f}")
    assert e.mean() <= r.mean()
