"""Seeded sampling (phase 4, sub-step 2): qengine/kernels/seeded_sampling.py via the Sampler.

Criteria (docs/phase-4-plan.md section 6):
  * the distribution is right: the same chi-square cases as the unseeded sampler (>= 100k draws,
    p > 1e-3, removed tokens never drawn), plus a row with exact bf16 ties at the top-k
    boundary (the seeded path keeps ties, like the reference);
  * the token of a (seed, output index) does not depend on the batch: alone, at another row,
    next to greedy / unseeded / other seeded rows whose top_k changes how candidates are built.
    Bit-identical, so the noise and the thresholds are per-row only.
"""

import pytest
import torch

from qengine.kernels.seeded_sampling import philox_key
from qengine.sampling import Sampler, SamplingParams
from sampling_reference import chi2_pvalue, filtered_probs, synthetic_logits
from test_sampler import CASES, P_MIN, V

ROWS, CALLS = 100, 1000


@pytest.fixture
def sampler():
    return Sampler(V, "cuda", max_rows=ROWS)


def _seeded_counts(sampler, logits_row, kw):
    """100 rows with seeds 0..99, output indices 0..999: 100k independent keyed draws."""
    x = logits_row.cuda().expand(ROWS, -1).contiguous()
    params = [SamplingParams(seed=s, **kw) for s in range(ROWS)]
    counts = torch.zeros(V, dtype=torch.int64, device="cuda")
    for step in range(CALLS):
        counts += torch.bincount(sampler(x, params, [step] * ROWS), minlength=V)
    return counts.cpu()


@pytest.mark.parametrize("name", list(CASES))
def test_seeded_distribution(sampler, name):
    kw = CASES[name]
    logits = synthetic_logits(V, seed=7)
    ref = filtered_probs(logits, **kw)
    counts = _seeded_counts(sampler, logits, kw)
    assert counts[ref == 0].sum() == 0
    p, bins = chi2_pvalue(counts, ref)
    print(f"\nseeded {name}: {bins} bins, p = {p:.4f}")
    assert p > P_MIN


def _tied_logits():
    """bf16-representable logits whose 10th and 11th most likely tokens are tied exactly."""
    x = synthetic_logits(V, seed=11).to(torch.bfloat16).float()
    top = x.topk(12).indices
    x[top[10]] = x[top[9]]
    return x


# The top-p case needs a nucleus wide enough to reach the tie, or it would not test ties.
@pytest.mark.parametrize("kw", [dict(temperature=1.0, top_k=10), dict(temperature=0.8, top_k=10, top_p=0.999)])
def test_seeded_keeps_ties_at_top_k_boundary(sampler, kw):
    logits = _tied_logits()
    ref = filtered_probs(logits, **kw)
    assert (ref > 0).sum() == 11  # the guard: the tie really puts 11 tokens in the top-10 set
    counts = _seeded_counts(sampler, logits, kw)
    assert counts[ref == 0].sum() == 0
    p, _ = chi2_pvalue(counts, ref)
    print(f"\nties {kw}: p = {p:.4f}, tied tokens drawn {counts[logits == logits.topk(10).values[-1]].tolist()}")
    assert p > P_MIN


SETTINGS = [dict(temperature=0.6, top_k=20, top_p=0.95), dict(temperature=1.0), dict(temperature=1.0, top_p=0.9),
            dict(temperature=0.8, min_p=0.05), dict(temperature=1.0, top_k=5000, top_p=0.99)]


@pytest.mark.parametrize("kw", SETTINGS)
def test_seeded_token_independent_of_batch(kw):
    """A row keyed (seed 42, step s) gets the same token alone and inside 64-row batches with
    different neighbours at different positions. bf16 logits (ties are common there)."""
    sampler = Sampler(V, "cuda")
    g = torch.Generator(device="cuda").manual_seed(0)
    neighbours = [SamplingParams(), SamplingParams(temperature=1.0, top_k=20),
                  SamplingParams(temperature=0.7, top_p=0.8), SamplingParams(temperature=1.0, top_k=1000, seed=7),
                  SamplingParams(temperature=1.0, seed=9), SamplingParams(temperature=0.5, top_k=3000, seed=1)]
    me = SamplingParams(seed=42, **kw)
    for step in range(20):
        row = (torch.randn(V, device="cuda", generator=g) * 3).to(torch.bfloat16)
        alone = sampler(row[None], [me], [step]).item()
        for trial, pos in enumerate((0, 17, 63)):
            x = (torch.randn(64, V, device="cuda", generator=g) * 3).to(torch.bfloat16)
            x[pos] = row
            params = [neighbours[(i + trial) % len(neighbours)] for i in range(64)]
            params[pos] = me
            steps = [(i * 7) % 50 for i in range(64)]
            steps[pos] = step
            assert sampler(x, params, steps)[pos].item() == alone, (step, pos)


def test_seeded_streams_differ():
    sampler = Sampler(V, "cuda")
    x = synthetic_logits(V, seed=3).cuda()[None]
    p = SamplingParams(temperature=1.0, seed=5)
    toks = [sampler(x, [p], [s]).item() for s in range(50)]
    assert len(set(toks)) > 5                                      # output index changes the draw
    other = [sampler(x, [SamplingParams(temperature=1.0, seed=6)], [s]).item() for s in range(50)]
    assert toks != other                                           # the seed changes the stream
    assert philox_key(1, 0) != philox_key(0, 1)                    # mixed, not added


def test_seed_requires_steps_and_validates():
    sampler = Sampler(V, "cuda")
    with pytest.raises(ValueError):
        sampler(torch.zeros(1, V, device="cuda"), [SamplingParams(temperature=1.0, seed=1)])
    for bad in (-1, 2**64, 1.5):
        with pytest.raises(ValueError):
            SamplingParams(seed=bad)
