"""Phase 7, sub-steps 2-5: speculative decoding keeps the output exactly.

Criterion (docs/phase-7-plan.md section 6, #1): in batch-invariant mode the greedy output of
every method is TOKEN-IDENTICAL to the non-speculative engine's, including requests that end
inside an accepted run (EOS, max_new_tokens, a stop string), chunked prefills next to verify
steps, and preemption. Verification rows themselves are bit-identical to sequential decoding.
"""

import gc

import pytest
import torch

from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks
from qengine.config import EngineConfig
from qengine.engine.llm_engine import LLMEngine
from qengine.engine.model_runner import ModelRunner, StepRequest
from qengine.model.qwen3 import build_model
from qengine.sampling.params import SamplingParams
from qengine.spec_decode.decoder import SpecConfig
from qengine.tokenizer import Qwen3Tokenizer

M17, M06, EAGLE = "models/Qwen3-1.7B", "models/Qwen3-0.6B", "models/Qwen3-1.7B_eagle3"

CODE = ("Rewrite this Python function with type hints and a docstring, keep everything else the same:\n\n"
        "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
        "            out.append(b[j]); j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n")
QUESTIONS = {
    "code": (CODE, SamplingParams(max_new_tokens=120)),
    "chat": ("Explain in a few sentences why the sky is blue.", SamplingParams(max_new_tokens=37)),
    "eos": ("What is 2+2? Answer with one word.", SamplingParams(max_new_tokens=64)),
    "stop": ("List the days of the week, one per line.", SamplingParams(max_new_tokens=80, stop=["Thursday"])),
}


def _free():
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def setup():
    tok = Qwen3Tokenizer(M17)
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=True))
    prompts = {k: tok.encode_chat([{"role": "user", "content": q}], enable_thinking=False)
               for k, (q, _) in QUESTIONS.items()}
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=300, tokenizer=tok)
    ref = {k: eng.generate([prompts[k]], QUESTIONS[k][1])[0] for k in prompts}
    del eng
    _free()
    yield tok, model, prompts, ref
    del model
    _free()


def test_verify_rows_equal_sequential_decoding(setup):
    tok, model, prompts, _ = setup
    cache = PagedKVCache(model.cfg, 64, "cuda", torch.bfloat16)
    runner = ModelRunner(model, cache, 512)
    p = prompts["code"]
    seq = SequenceBlocks()
    seq.grow(cache.pool, len(p) + 5)
    runner.forward([StepRequest(seq, p[:-1], 0)])
    tail = [p[-1], 1234, 567, 89, 4242]
    s = len(p) - 1
    one = [runner.forward([StepRequest(seq, [t], s + j)]).clone() for j, t in enumerate(tail)]
    rows = runner.forward([StepRequest(seq, [t], s + j) for j, t in enumerate(tail)])
    for j in range(len(tail)):
        assert torch.equal(rows[j], one[j][0]), f"row {j} differs from its sequential decode step"
    seq.free(cache.pool)


SPECS = {
    "ngram": lambda: SpecConfig("ngram", 4),
    "eagle3": lambda: SpecConfig("eagle3", 3, draft_dir=EAGLE),
    "draft": lambda: SpecConfig("draft", 3, draft_dir=M06),
}


@pytest.mark.parametrize("method", list(SPECS))
def test_greedy_output_is_identical(setup, method):
    tok, model, prompts, ref = setup
    # Small token budget: the long prompt is chunked, so prefill steps run next to verify steps.
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=300, max_batched_tokens=96, tokenizer=tok,
                    speculative=SPECS[method]())
    keys = list(prompts)
    reqs = {}
    # Staggered arrivals: one new request every 3 steps.
    i = step = 0
    while i < len(keys) or eng.has_unfinished():
        if i < len(keys) and step % 3 == 0:
            reqs[keys[i]] = eng.add_request(prompts[keys[i]], QUESTIONS[keys[i]][1])
            i += 1
        eng.step()
        step += 1
    st = eng.spec.stats
    print(f"\n{method}: {st}, accepted per step {st['accepted'] / max(st['steps'], 1):.2f}")
    for k in keys:
        assert reqs[k].output_ids == ref[k].output_ids, f"{method}/{k}: tokens differ"
        assert reqs[k].finish_reason == ref[k].finish_reason, k
        assert reqs[k].text == ref[k].text, k
    assert st["accepted"] > 0, "no proposal was ever accepted"
    assert eng.cache.pool.num_free == eng.cache.pool.num_blocks, "blocks leaked"
    del eng
    _free()


@pytest.mark.parametrize("method", ["ngram", "eagle3", "draft"])
def test_greedy_output_is_identical_under_preemption(setup, method):
    tok, model, prompts, _ = setup
    keys = ["chat", "eos", "stop"]
    params = SamplingParams(max_new_tokens=100, ignore_eos=True)
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=300, tokenizer=tok)
    ref = [eng.generate([prompts[k]], params)[0].output_ids for k in keys]
    del eng
    # Three requests of ~125 positions (8 blocks each) in 12 blocks: they must preempt.
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=12, max_batched_tokens=96, tokenizer=tok,
                    speculative=SPECS[method]())
    out = eng.generate([prompts[k] for k in keys], params)
    assert eng.scheduler.num_preemptions > 0, "the test did not preempt"
    for k, r, want in zip(keys, out, ref):
        assert r.output_ids == want, f"{method}/{k}: tokens differ after preemption"
    del eng
    _free()


def test_sampling_runs_and_seeds_reproduce(setup):
    tok, model, prompts, _ = setup
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=300, tokenizer=tok, speculative=SPECS["ngram"]())
    p = SamplingParams(max_new_tokens=60, temperature=0.8, top_p=0.95, top_k=20, seed=7)
    a = eng.generate([prompts["code"]], p)[0].output_ids
    b = eng.generate([prompts["code"]], p)[0].output_ids
    assert a == b and len(a) == 60
    assert all(0 <= t < model.cfg.vocab_size for t in a)
    del eng
    _free()


def test_unsupported_sampling_features_are_refused(setup):
    tok, model, prompts, _ = setup
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=64, tokenizer=tok, speculative=SPECS["ngram"]())
    for p in (SamplingParams(repetition_penalty=1.1), SamplingParams(logprobs=2), SamplingParams(min_tokens=3),
              SamplingParams(json_schema={"type": "object"})):
        with pytest.raises(ValueError, match="speculative decoding does not support"):
            eng.add_request(prompts["eos"], p)
    del eng
    _free()
