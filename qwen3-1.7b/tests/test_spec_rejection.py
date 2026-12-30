"""Phase 7, sub-step 1: the rejection sampler keeps the target distribution exactly.

Chi-square criterion fixed before running: 8 categories (df 7), critical value 29.9 at a
significance of 1e-4, fixed seeds (the test is deterministic)."""

import pytest
import torch

from qengine.spec_decode.rejection import rejection_sample, target_probs

CHI2_CRIT_DF7 = 29.9
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


def _chi2(counts: torch.Tensor, probs: torch.Tensor) -> float:
    n = counts.sum()
    exp = probs * n
    m = exp > 0
    assert counts[~m].sum() == 0, "a token with probability 0 was emitted"
    return (((counts[m] - exp[m]) ** 2) / exp[m]).sum().item()


def _dists(g, n, v):
    return torch.softmax(torch.randn(n, v, generator=g, device="cuda") * 1.5, dim=-1)


@cuda
@pytest.mark.parametrize("proposer", ["draft_model", "one_hot"])
def test_emitted_tokens_follow_the_target_distribution(proposer):
    V, K, N = 8, 3, 400_000
    g = torch.Generator(device="cuda").manual_seed(0)
    p_rows = _dists(g, K + 1, V)                       # target p_0..p_K
    q_rows = _dists(g, K, V)                           # draft q_0..q_{K-1}
    # Each trial = one "request": the draft samples its own d_1..d_K from q (as a draft model does).
    if proposer == "draft_model":
        d = torch.stack([torch.multinomial(q_rows[j], N, replacement=True, generator=g) for j in range(K)], dim=1)
        q = q_rows[None].expand(N, K, V)
    else:
        # A deterministic proposer (n-gram): fixed guesses, q one-hot.
        d = torch.tensor([3, 1, 5], device="cuda")[None].expand(N, K).contiguous()
        q = None
    p = p_rows[None].expand(N, K + 1, V).contiguous()
    acc, nxt = rejection_sample(p, d, q, torch.full((N,), K, device="cuda"), torch.zeros(N, dtype=torch.bool, device="cuda"), g)
    first = torch.where(acc > 0, d[:, 0], nxt)
    c1 = torch.bincount(first, minlength=V).float()
    s1 = _chi2(c1, p_rows[0])
    has2 = acc >= 1
    second = torch.where(acc[has2] > 1, d[has2, 1], nxt[has2])
    c2 = torch.bincount(second, minlength=V).float()
    s2 = _chi2(c2, p_rows[1])
    print(f"\n{proposer}: chi2 first token {s1:.1f}, second token {s2:.1f} (critical {CHI2_CRIT_DF7}); "
          f"mean accepted {acc.float().mean().item():.3f}")
    assert s1 < CHI2_CRIT_DF7 and s2 < CHI2_CRIT_DF7


@cuda
def test_greedy_accepts_exactly_the_argmax_prefix():
    V = 10
    p = torch.zeros(2, 4, V, device="cuda")
    for r, row in enumerate([[4, 2, 7, 1], [4, 2, 7, 1]]):
        for j, t in enumerate(row):
            p[r, j, t] = 1.0
    d = torch.tensor([[4, 2, 9], [4, 2, 7]], device="cuda")
    acc, nxt = rejection_sample(p, d, None, torch.tensor([3, 3], device="cuda"), torch.ones(2, dtype=torch.bool, device="cuda"))
    assert acc.tolist() == [2, 3] and nxt.tolist() == [7, 1]      # mismatch -> correction; all ok -> bonus
    acc, nxt = rejection_sample(p, d, None, torch.tensor([1, 0], device="cuda"), torch.ones(2, dtype=torch.bool, device="cuda"))
    assert acc.tolist() == [1, 0] and nxt.tolist() == [2, 4]      # num_draft limits what is checked


def _ref_probs(x, t, k, tp, mp):
    """Plain loop reference of temperature -> min-p -> top-k -> top-p with HF tie semantics."""
    x = [v / t for v in x]
    import math
    e = [math.exp(v - max(x)) for v in x]
    pr = [v / sum(e) for v in e]
    keep = [pr[i] >= mp * max(pr) for i in range(len(x))]
    if k:
        kth = sorted([x[i] for i in range(len(x)) if keep[i]] + [-1e30] * len(x), reverse=True)[k - 1]
        keep = [keep[i] and x[i] >= kth for i in range(len(x))]
    kept = sorted([i for i in range(len(x)) if keep[i]], key=lambda i: -x[i])
    z = sum(math.exp(x[i]) for i in kept)
    mass, final = 0.0, set()
    thr = None
    for i in kept:
        if mass < tp or not final:
            final.add(i)
            thr = x[i]
        mass += math.exp(x[i]) / z
    final |= {i for i in kept if x[i] >= thr}
    z2 = sum(math.exp(x[i]) for i in final)
    return [math.exp(x[i]) / z2 if i in final else 0.0 for i in range(len(x))]


@cuda
@pytest.mark.parametrize("t,k,tp,mp", [(0.7, 0, 1.0, 0.0), (1.0, 3, 1.0, 0.0), (0.6, 20, 0.95, 0.0),
                                       (1.2, 0, 0.5, 0.0), (1.0, 0, 1.0, 0.3), (0.8, 4, 0.7, 0.05)])
def test_target_probs_match_the_pipeline_reference(t, k, tp, mp):
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(30, generator=g) * 2).round(decimals=1)       # rounding creates ties
    got = target_probs(x[None].cuda(), torch.tensor([t], device="cuda"), torch.tensor([k], device="cuda"),
                       torch.tensor([tp], device="cuda"), torch.tensor([mp], device="cuda"))[0].cpu()
    ref = torch.tensor(_ref_probs(x.tolist(), t, k, tp, mp))
    assert torch.allclose(got, ref.float(), atol=1e-6), (got, ref)
