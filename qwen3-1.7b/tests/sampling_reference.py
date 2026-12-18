"""Plain-torch references for the sampler tests (phase 4).

`filtered_probs` is the exact distribution the sampler must draw from, written the slow and
obvious way (fp64, full sort), in the documented pipeline order:
temperature -> min-p -> top-k -> top-p.
`chi2_pvalue` checks a histogram of draws against it.
"""

from __future__ import annotations

import torch


def filtered_probs(logits: torch.Tensor, temperature: float, top_k: int = 0, top_p: float = 1.0,
                   min_p: float = 0.0) -> torch.Tensor:
    """logits: [V] -> probabilities [V] (fp64) after every filter, renormalized."""
    x = logits.double() / temperature
    probs = torch.softmax(x, dim=-1)
    if min_p > 0:
        probs = torch.where(probs < min_p * probs.max(), 0.0, probs)
        probs = probs / probs.sum()
    if 0 < top_k < probs.numel():
        kth = probs.topk(top_k).values[-1]
        probs = torch.where(probs < kth, 0.0, probs)
        probs = probs / probs.sum()
    if top_p < 1.0:
        sorted_p, idx = probs.sort(descending=True)
        before = sorted_p.cumsum(0) - sorted_p      # mass of the strictly more likely tokens
        keep_sorted = before < top_p                # smallest prefix whose mass reaches top_p
        keep = torch.zeros_like(keep_sorted).scatter(0, idx, keep_sorted)
        probs = torch.where(keep, probs, 0.0)
        probs = probs / probs.sum()
    return probs


def chi2_pvalue(counts: torch.Tensor, probs: torch.Tensor) -> tuple[float, int]:
    """Pearson chi-square goodness of fit of `counts` (draws per token) against `probs`.

    Tokens expected fewer than 5 times are pooled into one bin (the textbook validity rule for
    the chi-square approximation). Returns (p-value, number of bins). Tokens with probability 0
    must never be drawn: callers check that separately and exactly.
    """
    counts = counts.double().cpu()
    probs = probs.double().cpu()
    n = counts.sum()
    expected = probs * n
    big = expected >= 5
    obs = [counts[big]]
    exp = [expected[big]]
    rest_e = expected[~big].sum()
    if rest_e > 0:
        obs.append(counts[~big & (probs > 0)].sum().reshape(1))
        exp.append(rest_e.reshape(1))
    obs, exp = torch.cat(obs), torch.cat(exp)
    stat = ((obs - exp) ** 2 / exp).sum()
    df = obs.numel() - 1
    # Survival function of chi2(df) = regularized upper incomplete gamma Q(df/2, stat/2).
    p = torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64), stat / 2)
    return float(p), obs.numel()


def synthetic_logits(vocab: int, seed: int, num_peaks: int = 64, peak: float = 8.0) -> torch.Tensor:
    """A model-like row of `vocab` logits: a long N(0, 1) tail plus `num_peaks` likely tokens at
    peak +- 2. At temperature 1 the peaks hold most of the mass but the tail is not negligible,
    so every filter has something to cut."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(vocab, generator=g)
    idx = torch.randperm(vocab, generator=g)[:num_peaks]
    x[idx] += peak + 2 * torch.randn(num_peaks, generator=g)
    return x
