"""Rejection sampling for speculative decoding (Leviathan et al. 2023; Chen et al. 2023).

A proposer guessed d_1..d_k after the request's last token. The target's verification pass gives
the target distributions p_0..p_k (p_j = the distribution of the token after d_j; p_0 after the
last real token). The proposer's distributions q_0..q_{k-1} (q_j proposed d_{j+1}) are known
for a draft model, and one-hot for a deterministic proposer (n-gram, greedy draft).

    for j = 0 .. k-1:
        accept d_{j+1} with probability min(1, p_j(d) / q_j(d))
        on rejection: emit one token ~ normalize(max(0, p_j - q_j)) and stop
    all k accepted: emit a bonus token ~ p_k

Why this is exact: P(emit x first) = min(p(x), q(x)) + P(reject) * max(0, p(x) - q(x)) / Z = p(x)
(the residual's mass Z is exactly P(reject)). So the tokens are distributed as if the target had
sampled them one by one; the proposer only changes how many come out per pass.

Greedy rows (temperature 0) are the limit case: accept iff d == argmax p_j; the emitted token
is argmax p at the first mismatch (or the bonus). We compute that case with argmax directly
(exact, no floating-point comparisons of 0/1 probabilities).
"""

from __future__ import annotations

import torch


def target_probs(logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor,
                 top_p: torch.Tensor, min_p: torch.Tensor, filters: bool = True) -> torch.Tensor:
    """fp32 probabilities [N, V] after the phase 4 pipeline order: temperature -> min-p -> top-k
    -> top-p (ties at a threshold are kept, HF semantics). Rows with temperature 0 are not
    meaningful here (the caller uses argmax for them); they get temperature 1.

    temperature/top_p/min_p: float [N]; top_k: int [N] (0 = off)."""
    x = logits.float() / torch.where(temperature > 0, temperature, 1.0)[:, None]
    p = torch.softmax(x, dim=-1)
    if not filters:  # the caller knows no row has top-k / top-p / min-p: skip the sort
        return p
    # min-p: drop tokens below min_p x the largest probability.
    pmax = p.amax(dim=-1, keepdim=True)
    x = torch.where(p < min_p[:, None] * pmax, float("-inf"), x)
    srt, _ = x.sort(dim=-1, descending=True)
    # top-k: the k-th largest logit is the threshold (ties with it are kept).
    k = torch.where(top_k > 0, top_k, x.shape[-1]).clamp(max=x.shape[-1])
    kth = srt.gather(1, (k - 1)[:, None])
    x = torch.where(x < kth, float("-inf"), x)
    # top-p on what is left: keep the most likely tokens until their mass reaches top_p.
    srt = torch.where(srt < kth, float("-inf"), srt)
    ps = torch.softmax(srt, dim=-1)
    before = ps.cumsum(dim=-1) - ps                       # mass of strictly more likely tokens
    keep = before < top_p[:, None]
    keep[:, 0] = True                                      # the most likely token always stays
    # threshold = smallest kept logit; ties with it are kept too
    thr = torch.where(keep, srt, float("inf")).amin(dim=-1, keepdim=True)
    x = torch.where(x < thr, float("-inf"), x)
    return torch.softmax(x, dim=-1)


def rejection_sample(p: torch.Tensor, draft: torch.Tensor, q: torch.Tensor | None, num_draft: torch.Tensor,
                     greedy: torch.Tensor, generator: torch.Generator | None = None
                     ) -> tuple[torch.Tensor, torch.Tensor]:
    """Verify the drafts of R requests at once.

    p:         [R, K+1, V] fp32 target probabilities (ignored for greedy rows except argmax)
    draft:     [R, K] int64 proposed tokens (entries beyond num_draft[r] are ignored)
    q:         [R, K, V] fp32 proposer probabilities, or None = deterministic (one-hot) proposals
    num_draft: [R] int64, k_r <= K
    greedy:    [R] bool
    Returns (accepted [R] int64: how many drafts were kept, next_token [R] int64: the token emitted
    after them, a correction or the bonus). Emitted tokens = draft[r, :accepted[r]] + [next_token[r]].
    """
    R, K1, V = p.shape
    K = K1 - 1
    dev = p.device
    j = torch.arange(K, device=dev)
    valid = j[None, :] < num_draft[:, None]                                   # [R, K]
    d = draft.clamp(min=0)
    argmax = p.argmax(dim=-1)                                                  # [R, K+1]
    if K:
        pd = p[:, :K].gather(2, d[:, :, None]).squeeze(2)                      # p_j(d_{j+1})
        qd = torch.ones_like(pd) if q is None else q.gather(2, d[:, :, None]).squeeze(2)
        u = torch.rand(R, K, device=dev, generator=generator)
        ok = u * qd < pd                                                       # u < p/q without a division
        ok = torch.where(greedy[:, None], argmax[:, :K] == d, ok) & valid
        # accepted = index of the first False (or num_draft when all valid ones passed)
        acc = torch.where(ok, 0, 1).cumsum(dim=1).eq(0).sum(dim=1)
    else:
        acc = torch.zeros(R, dtype=torch.long, device=dev)
    rows = torch.arange(R, device=dev)
    p_at = p[rows, acc]                                                        # [R, V]
    rejected = acc < num_draft
    resid = p_at
    if K:
        d_at = d[rows, acc.clamp(max=K - 1)]
        if q is None:
            # one-hot proposal: max(0, p - onehot(d)) = p with d removed
            resid = torch.where(rejected[:, None] & (torch.arange(V, device=dev)[None, :] == d_at[:, None]), 0.0, p_at)
        else:
            q_at = q[rows, acc.clamp(max=K - 1)]
            resid = torch.where(rejected[:, None], (p_at - q_at).clamp(min=0), p_at)
        # p == q exactly gives a zero residual; a rejection then has probability 0, but keep a
        # valid distribution for the draw.
        resid = torch.where(resid.sum(dim=1, keepdim=True) > 0, resid, p_at)
    sampled = torch.multinomial(resid, 1, generator=generator).squeeze(1)
    nxt = torch.where(greedy, argmax[rows, acc], sampled)
    return acc, nxt
