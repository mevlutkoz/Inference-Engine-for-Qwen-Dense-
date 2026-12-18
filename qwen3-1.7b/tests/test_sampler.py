"""The batched sampler (phase 4, sub-step 1).

Criteria (docs/phase-4-plan.md section 6): every sampling parameter has a test. Distribution
tests draw >= 100k tokens with fixed seeds (deterministic, not flaky) and pass when the
chi-square p-value against the exact filtered distribution (tests/sampling_reference.py) is
> 1e-3. Support checks are exact: a token the filters remove is never drawn.
"""

import pytest
import torch

from qengine.sampling import Sampler, SamplingParams
from sampling_reference import chi2_pvalue, filtered_probs, synthetic_logits

V = 151936          # Qwen3's vocab: the kernels must handle the real row length
ROWS = 100          # identical rows per sampler call
CALLS = 1000        # -> 100k draws per distribution
P_MIN = 1e-3


def _draws(sampler, logits_row, params, rows=ROWS, calls=CALLS):
    x = logits_row.cuda().expand(rows, -1).contiguous()
    counts = torch.zeros(V, dtype=torch.int64, device="cuda")
    for _ in range(calls):
        t = sampler(x, [params] * rows)
        counts += torch.bincount(t, minlength=V)
    return counts


@pytest.fixture
def sampler():
    torch.manual_seed(1234)  # the FlashInfer kernels draw from torch's default CUDA generator
    return Sampler(V, "cuda", max_rows=ROWS)


def test_params_validation():
    for bad in (dict(temperature=-0.1), dict(temperature=float("nan")), dict(top_k=-1),
                dict(top_p=0.0), dict(top_p=1.5), dict(min_p=-0.1), dict(min_p=1.1),
                dict(max_new_tokens=0)):
        with pytest.raises(ValueError):
            SamplingParams(**bad)
    assert SamplingParams().greedy  # the default keeps phases 1-3 behaviour


def test_all_greedy_is_argmax(sampler):
    x = torch.randn(64, V, device="cuda", dtype=torch.bfloat16)
    before = x.clone()
    t = sampler(x, [SamplingParams()] * 64)
    assert torch.equal(t, x.argmax(-1))
    assert torch.equal(x, before)  # the sampler never modifies the caller's logits


CASES = {
    "temperature_0.7": dict(temperature=0.7),
    "temperature_1.5": dict(temperature=1.5),
    "top_k_10": dict(temperature=1.0, top_k=10),
    "top_p_0.8": dict(temperature=1.0, top_p=0.8),
    "top_p_0.999": dict(temperature=1.0, top_p=0.999),   # nucleus keeps ~150k tail tokens
    "top_k_5000": dict(temperature=1.0, top_k=5000),     # filter path with a long kept tail
    "min_p_0.05": dict(temperature=1.0, min_p=0.05),
    "qwen3_thinking": dict(temperature=0.6, top_k=20, top_p=0.95),   # Qwen3's recommended set
    "all_filters": dict(temperature=0.8, top_k=40, top_p=0.9, min_p=0.02),
}


@pytest.mark.parametrize("name", list(CASES))
def test_distribution(sampler, name):
    kw = CASES[name]
    logits = synthetic_logits(V, seed=7)
    ref = filtered_probs(logits, **kw)
    counts = _draws(sampler, logits, SamplingParams(**kw)).cpu()
    assert counts.sum() == ROWS * CALLS
    outside = counts[ref == 0].sum().item()
    assert outside == 0, f"{outside} draws of tokens the filters remove"
    p, bins = chi2_pvalue(counts, ref)
    kept = int((ref > 0).sum())
    print(f"\n{name}: kept {kept} tokens, {bins} chi-square bins, p = {p:.4f}")
    assert p > P_MIN


def test_filters_actually_cut():
    """Guards the test itself: each filter case must remove tokens the plain distribution keeps,
    otherwise the support check above would prove nothing."""
    logits = synthetic_logits(V, seed=7)
    plain = (filtered_probs(logits, 1.0) > 0).sum()
    for name, kw in CASES.items():
        if set(kw) - {"temperature"}:
            assert (filtered_probs(logits, **kw) > 0).sum() < plain, name


MIXED_SETS = {
    # A temperature-only row forces the full-vocab path for the whole batch.
    "full_path": [dict(temperature=0.7), dict(temperature=1.0, top_k=10),
                  dict(temperature=0.6, top_k=20, top_p=0.95), dict(temperature=1.0, min_p=0.05)],
    # Every row has 1 <= top_k <= 1024: the top-k path, with a different k per row (rows with
    # k < k_max are masked inside the [R, k_max] candidates).
    "top_k_path": [dict(temperature=1.0, top_k=5), dict(temperature=0.6, top_k=20, top_p=0.95),
                   dict(temperature=1.2, top_k=50, min_p=0.02), dict(temperature=1.0, top_k=1000, top_p=0.99)],
}


@pytest.mark.parametrize("name", list(MIXED_SETS))
def test_mixed_batch(sampler, name):
    """One sampler call, rows with different parameters (and greedy rows) interleaved: each row
    follows its own distribution, greedy rows are exactly argmax."""
    sets = MIXED_SETS[name]
    logits = [synthetic_logits(V, seed=s) for s in range(len(sets))]
    greedy_logits = synthetic_logits(V, seed=99)
    # Row layout: set0, set1, set2, set3, greedy, set0, ... (period 5), 100 rows.
    row_kind = [i % 5 for i in range(ROWS)]
    x = torch.stack([logits[k] if k < 4 else greedy_logits for k in row_kind]).cuda()
    params = [SamplingParams(**sets[k]) if k < 4 else SamplingParams() for k in row_kind]
    kinds = torch.tensor(row_kind, device="cuda")
    counts = torch.zeros(4, V, dtype=torch.int64, device="cuda")
    calls = 5 * CALLS  # 20 rows per set per call -> 100k draws per set
    for _ in range(calls):
        t = sampler(x, params)
        assert torch.all(t[kinds == 4] == greedy_logits.argmax())
        for k in range(4):
            counts[k] += torch.bincount(t[kinds == k], minlength=V)
    for k, kw in enumerate(sets):
        ref = filtered_probs(logits[k], **kw)
        c = counts[k].cpu()
        assert c[ref == 0].sum() == 0
        p, _ = chi2_pvalue(c, ref)
        print(f"\n{name} set {k} {kw}: p = {p:.4f}")
        assert p > P_MIN


def test_reproducible_with_torch_seed():
    """Unseeded requests draw from torch's CUDA generator: the same torch seed and the same
    batch give the same tokens (per-request seeds that survive batching come in sub-step 2)."""
    x = synthetic_logits(V, seed=3).cuda().expand(16, -1).contiguous()
    p = [SamplingParams(temperature=1.0, top_p=0.9)] * 16
    runs = []
    for _ in range(2):
        torch.manual_seed(5)
        s = Sampler(V, "cuda")
        runs.append(torch.stack([s(x, p) for _ in range(10)]))
    assert torch.equal(runs[0], runs[1])
    assert runs[0].unique().numel() > 1  # it really samples
