"""Raw logprobs (phase 4, sub-step 4): values, ranks and top-N against an fp64 reference."""

import pytest
import torch

from qengine.sampling import SamplingParams
from qengine.sampling.logprobs import compute_logprobs, to_host
from sampling_reference import synthetic_logits

V = 151936
TOL = 1e-5  # the plan's criterion (section 6)


def _batch(R=12, seed=0):
    rows = [synthetic_logits(V, seed + i) for i in range(R)]
    return torch.stack(rows).to("cuda", torch.bfloat16)


def _check(logits, tokens, params, got):
    ref = torch.log_softmax(logits.double(), dim=-1).cpu()  # independent fp64 reference
    asked = [i for i, p in enumerate(params) if p.logprobs is not None]
    assert sorted(got) == asked  # rows that do not ask get nothing
    for i in asked:
        e, n, r = got[i], params[i].logprobs, ref[i]
        assert e.token_id == tokens[i]
        assert abs(e.logprob - r[tokens[i]].item()) <= TOL
        assert e.rank == int((r > r[tokens[i]]).sum()) + 1
        assert len(e.top) == n
        vals = [lp for _, lp in e.top]
        assert vals == sorted(vals, reverse=True)
        for t, lp in e.top:
            assert abs(lp - r[t].item()) <= TOL
        if n:
            # The N returned are really the N largest: nothing outside them is larger.
            rest = r.clone()
            rest[[t for t, _ in e.top]] = -float("inf")
            assert rest.max().item() <= vals[-1] + TOL
            assert len({t for t, _ in e.top}) == n


def test_mixed_batch_values_ranks_and_top_n():
    logits = _batch()
    ns = [None, 0, 1, 5, 20, None, 3, 20, None, 0, 7, 2]
    params = [SamplingParams(logprobs=n) for n in ns]
    # Sampled tokens of every kind: the argmax, a mid-ranked one, the least likely one.
    tokens = logits.float().argmax(-1)
    tokens[3] = logits[3].float().argsort(descending=True)[7]
    tokens[4] = logits[4].float().argmin()
    tokens[6] = logits[6].float().argsort(descending=True)[1234]
    lg = compute_logprobs(logits, tokens, params)
    tok_list = tokens.tolist()
    got = to_host(lg, tok_list, params)
    _check(logits, tok_list, params, got)
    assert got[2].rank == 1 and got[2].top[0][0] == tok_list[2]  # argmax: rank 1, top-1 itself
    assert got[3].rank == 8
    assert got[4].rank > 100_000 and got[4].logprob < got[4].top[-1][1]


def test_raw_logprobs_ignore_sampling_settings():
    """Raw mode: temperature, filters and penalties do not change the reported numbers."""
    logits = _batch(2, seed=5)
    tokens = logits.float().argmax(-1)
    plain = to_host(compute_logprobs(logits, tokens, [SamplingParams(logprobs=5)] * 2), tokens.tolist(),
                    [SamplingParams(logprobs=5)] * 2)
    hot = [SamplingParams(logprobs=5, temperature=0.3, top_k=20, top_p=0.5, repetition_penalty=1.5)] * 2
    assert to_host(compute_logprobs(logits, tokens, hot), tokens.tolist(), hot) == plain


def test_no_row_asks_returns_none_and_logits_untouched():
    logits = _batch(3)
    before = logits.clone()
    assert compute_logprobs(logits, logits.argmax(-1), [SamplingParams()] * 3) is None
    compute_logprobs(logits, logits.argmax(-1), [SamplingParams(logprobs=20)] * 3)
    assert torch.equal(logits, before)


@pytest.mark.parametrize("bad", [-1, 21, 1.5, True])
def test_logprobs_validation(bad):
    with pytest.raises(ValueError):
        SamplingParams(logprobs=bad)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_extreme_rows(dtype):
    """Rows whose max sits in the LAST block (the running sum is rescaled many times), a peaked
    row (logprob of the rest near -120), a flat row (every rank 1) and a negative row."""
    g = torch.Generator().manual_seed(3)
    rows = torch.randn(4, V, generator=g) * 2
    rows[0, -5] = 40.0                       # max in the last, partial block
    rows[1, 17] = 120.0                      # all other tokens have logprob ~ -120
    rows[2] = 0.25                           # flat: ties everywhere
    rows[3] = rows[3] - 80.0                 # far from 0
    rows[0, :8192] = -1e30                   # leading blocks far below (no -inf in raw logits,
                                             # but the online max must survive them)
    logits = rows.to("cuda", dtype)
    tokens = torch.tensor([3, 5, 99, 7], device="cuda")
    params = [SamplingParams(logprobs=4)] * 4
    got = to_host(compute_logprobs(logits, tokens, params), tokens.tolist(), params)
    _check(logits, tokens.tolist(), params, got)
    assert got[2].rank == 1 and abs(got[2].logprob + torch.log(torch.tensor(float(V))).item()) <= TOL
