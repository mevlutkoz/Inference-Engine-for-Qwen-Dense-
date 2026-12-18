"""Penalties and min_tokens (phase 4, sub-step 3).

Criterion (docs/phase-4-plan.md section 6): penalties are bit-identical (fp32) to a plain-torch
reference. The repetition part of the reference is HF's own RepetitionPenaltyLogitsProcessor;
frequency and presence are OpenAI's formulas written out with bincount. The reference is
rebuilt from the full token history at every step, while the engine updates its counts
incrementally on the GPU: equality over several steps checks that bookkeeping too.
"""

import random
from types import SimpleNamespace

import pytest
import torch
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

from qengine.sampling import Sampler, SamplingParams
from test_sampler import V

EOS = frozenset({151645, 151643})


def _req(rid, prompt, out=()):
    return SimpleNamespace(request_id=rid, prompt_len=len(prompt), token_ids=list(prompt) + list(out),
                           eos_token_ids=EOS)


def reference(x_row: torch.Tensor, req, p: SamplingParams) -> torch.Tensor:
    x = x_row.float().clone()[None]
    if p.repetition_penalty != 1.0:
        x = RepetitionPenaltyLogitsProcessor(p.repetition_penalty)(torch.tensor([req.token_ids], device=x.device), x)
    out = req.token_ids[req.prompt_len:]
    counts = torch.bincount(torch.tensor(out, dtype=torch.long, device=x.device), minlength=V).float()
    x = x - p.frequency_penalty * counts
    x = x - p.presence_penalty * (counts > 0).float()
    return x[0]


PARAMS = [SamplingParams(),                                             # untouched row
          SamplingParams(repetition_penalty=1.3),
          SamplingParams(repetition_penalty=0.8),                        # < 1 encourages repeats
          SamplingParams(frequency_penalty=0.7),
          SamplingParams(presence_penalty=-0.5),
          SamplingParams(repetition_penalty=1.1, frequency_penalty=0.3, presence_penalty=0.4),
          SamplingParams(temperature=0.8, top_k=20, repetition_penalty=1.2, frequency_penalty=1.5)]


def test_penalties_bit_identical_over_steps():
    rng = random.Random(0)
    sampler = Sampler(V, "cuda")
    reqs, params = [], []
    for i in range(14):
        p = PARAMS[i % len(PARAMS)]
        prompt = [rng.randrange(V) for _ in range(rng.randrange(5, 300))]
        # Some requests arrive with an output history full of repeats (the slot is built from
        # it), the others start empty and grow it step by step (incremental counts).
        out = [rng.choice(prompt[:10] + [7, 7, 7, 42]) for _ in range(rng.randrange(0, 40))] if i % 2 else []
        reqs.append(_req(f"r{i}", prompt, out))
        params.append(p)
    g = torch.Generator(device="cuda").manual_seed(0)
    for step in range(6):
        logits = (torch.randn(len(reqs), V, device="cuda", generator=g) * 4).to(torch.bfloat16)
        steps = [len(r.token_ids) - r.prompt_len for r in reqs]
        x = sampler.penalized_logits(logits, params, steps, reqs)
        for i, (r, p) in enumerate(zip(reqs, params)):
            ref = reference(logits[i], r, p)
            assert torch.equal(x[i], ref), (step, i, p, (x[i] - ref).abs().max().item())
        torch.manual_seed(step)
        toks = sampler(logits, params, steps, reqs).tolist()
        for r, t in zip(reqs, toks):
            r.token_ids.append(t)
    changed = [not torch.equal(x[i], logits[i].float()) for i in range(len(reqs))]
    assert not changed[0] and all(changed[1:7])  # guard: penalties really changed those rows


def test_penalty_slots_grow_and_release():
    """20 penalized requests (> the first 8 slots): growing the pool keeps earlier counts."""
    sampler = Sampler(V, "cuda")
    p = SamplingParams(frequency_penalty=1.0)
    reqs = [_req(f"q{i}", [1, 2, 3], [i, i, 100 + i]) for i in range(20)]
    logits = torch.zeros(20, V, device="cuda")
    x = sampler.penalized_logits(logits, [p] * 20, [3] * 20, reqs)
    for i in range(20):
        assert x[i, i].item() == -2.0 and x[i, 100 + i].item() == -1.0
    assert sampler.num_slots_in_use == 20 and sampler.counts.shape[0] == 32
    for r in reqs:
        sampler.release(r.request_id)
    assert sampler.num_slots_in_use == 0
    # A freed slot is rebuilt from the new request's tokens, not reused stale.
    x = sampler.penalized_logits(logits[:1], [p], [0], [_req("fresh", [5])])
    assert torch.equal(x[0], logits[0])


def test_min_tokens_masks_stop_tokens_until_reached():
    sampler = Sampler(V, "cuda")
    logits = torch.zeros(3, V, device="cuda")
    p = SamplingParams(min_tokens=4)
    reqs = [_req(f"m{i}", [1]) for i in range(3)]
    x = sampler.penalized_logits(logits, [p, p, SamplingParams(min_tokens=4, ignore_eos=True)], [3, 4, 0], reqs)
    eos = list(EOS)
    assert torch.isinf(x[0, eos]).all() and (x[0, eos] < 0).all()   # 3 < 4: forbidden
    assert (x[1, eos] == 0).all()                                     # reached
    assert (x[2, eos] == 0).all()                                     # ignore_eos: nothing to forbid
    assert (x[0, :100] == 0).all()                                    # nothing else touched


def test_penalty_params_validation():
    for bad in (dict(repetition_penalty=0.0), dict(frequency_penalty=2.5), dict(presence_penalty=-3.0),
                dict(min_tokens=-1), dict(min_tokens=200, max_new_tokens=100)):
        with pytest.raises(ValueError):
            SamplingParams(**bad)
    assert not SamplingParams().has_penalties
