"""Engine loop with the real model (phase 3, sub-step 3).

Criteria (docs/phase-3-plan.md section 6, default mode; "same_engine" near-tie rule, phase 3
change log): each request's greedy output when requests arrive at different steps, share steps
with a small token budget (chunked prefill mixed with decodes) or get preempted and recomputed,
equals its output when run alone, or the first divergence is a near-tie. Every block returns.
"""

import gc

import pytest
import torch

from qengine.config import EngineConfig
from qengine.engine.llm_engine import LLMEngine
from qengine.engine.request import RequestStatus, SamplingParams
from qengine.model.compare import first_divergence, hf_fp32_last_logits, near_tie_verdict
from qengine.model.qwen3 import build_model
from qengine.tokenizer import Qwen3Tokenizer

M17 = "models/Qwen3-1.7B"


def _prompts(tok):
    doc = tok.decode(tok.encode(open("CLAUDE.md").read())[:950])
    chat = lambda text, think=False: tok.encode_chat([{"role": "user", "content": text}], enable_thinking=think)  # noqa: E731
    return {
        "one_token": tok.encode("The"),
        "chat_short": chat("Türkiye'nin başkenti neresidir? Kısaca açıkla."),
        "chat_thinking": chat("What is a KV cache in LLM inference?", think=True),
        "long_doc": chat(doc + "\n\nSummarize the text above in three sentences."),
        "haiku": chat("Write a haiku about GPUs."),
        "rope": chat("Explain rotary position embeddings in two sentences."),
        "math": chat("What is 17 * 23? Answer with the number only."),
        "list": chat("List three prime numbers greater than 100."),
    }


NEW = 40
ARRIVAL = {"one_token": 0, "chat_short": 0, "long_doc": 1, "chat_thinking": 3,
           "haiku": 5, "rope": 9, "math": 9, "list": 20}


def _params():
    return SamplingParams(max_new_tokens=NEW, ignore_eos=True, keep_logits=True)


@pytest.fixture(scope="module")
def runs():
    tok = Qwen3Tokenizer(M17)
    prompts = _prompts(tok)
    model, _ = build_model(M17, "cuda", torch.bfloat16, engine=EngineConfig())
    # alone: one request at a time, whole prompt in one step
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=400)
    alone = {k: eng.generate([p], _params())[0] for k, p in prompts.items()}
    del eng
    # staggered arrivals, budget 256 -> long_doc is prefilled in 4 chunks next to decodes
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=400, max_batched_tokens=256)
    stag, step = {}, 0
    while len(stag) < len(prompts) or eng.has_unfinished():
        for k in prompts:
            if ARRIVAL[k] == step and k not in stag:
                stag[k] = eng.add_request(prompts[k], _params())
        if eng.has_unfinished():
            eng.step()
        step += 1
    stag_free = eng.cache.pool.num_free == eng.cache.pool.num_blocks
    del eng
    # preemption stress: all 8 at once in a pool too small for them (sum of needs ~150 blocks)
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=1 + 80, max_batched_tokens=512)
    pre = dict(zip(prompts, eng.generate(list(prompts.values()), _params())))
    pre_stats = {"preemptions": eng.scheduler.num_preemptions, "steps": eng.num_steps,
                 "free": eng.cache.pool.num_free == eng.cache.pool.num_blocks}
    del eng, model
    gc.collect()
    torch.cuda.empty_cache()
    need = []
    for tag, runs_ in (("stag", stag), ("pre", pre)):
        for k in prompts:
            f = first_divergence(runs_[k].output_ids, alone[k].output_ids)
            if f is not None:
                need.append((tag, k, prompts[k] + alone[k].output_ids[:f]))
    fp32 = dict(zip([(t, k) for t, k, _ in need], hf_fp32_last_logits(M17, [p for _, _, p in need]))) if need else {}
    return {"prompts": prompts, "alone": alone, "stag": stag, "pre": pre, "fp32": fp32,
            "stag_free": stag_free, "pre_stats": pre_stats}


def _check(a, b, fp32, label):
    assert a.status is RequestStatus.FINISHED and len(a.output_ids) == NEW
    first = first_divergence(a.output_ids, b.output_ids)
    if first is None:
        print(f"{label}: identical ({NEW} tokens)")
        return
    v = near_tie_verdict(first, a.output_ids[first], b.output_ids[first], a.step_logits[first],
                         b.step_logits[first], fp32, rule="same_engine")
    print(f"{label}: {v}")
    assert v.ok


NAMES = list(ARRIVAL)


@pytest.mark.parametrize("name", NAMES)
def test_staggered_arrivals_match_alone(runs, name):
    _check(runs["stag"][name], runs["alone"][name], runs["fp32"].get(("stag", name)), f"staggered {name}")


@pytest.mark.parametrize("name", NAMES)
def test_preempted_requests_match_alone(runs, name):
    _check(runs["pre"][name], runs["alone"][name], runs["fp32"].get(("pre", name)),
           f"stress {name} (preempted {runs['pre'][name].num_preemptions}x)")


def test_preemption_happened_and_no_block_leaked(runs):
    st = runs["pre_stats"]
    print(f"\nstress: {st['steps']} steps, {st['preemptions']} preemptions")
    assert st["preemptions"] > 0
    assert st["free"] and runs["stag_free"]
