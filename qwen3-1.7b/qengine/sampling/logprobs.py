"""Logprobs of the sampled tokens (phase 4, sub-step 4).

"Raw" logprobs, as vLLM V1 returns by default: log_softmax of the model's own logits, before
penalties, temperature and filters. They answer "how likely did the MODEL find this token?",
which is what scoring, classifiers and confidence estimates need, and they do not change when
the caller changes temperature or top-p. (The distribution the sampler actually drew from is
different: at T = 0.6 with top-k 20 a token can have p = 0.4 there and p = 0.2 here.)

For each row that asks (SamplingParams.logprobs = N, 0 <= N <= MAX_LOGPROBS):

    logprob   log p(sampled token)
    rank      1 + number of tokens with a strictly larger logprob (1 = the argmax; ties share
              the better rank, as in vLLM)
    top       the N most likely tokens and their logprobs, most likely first

Everything stays on the GPU; the engine copies the results with the sampled tokens. Rows that
do not ask cost nothing: they are not even selected. In logprob = x_t - logsumexp(x) everything
is fp32: in bf16 a logprob of -12.3 would be stored with a step of 0.06.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from qengine.kernels.logprobs import lse_and_rank

MAX_LOGPROBS = 20  # OpenAI's top_logprobs limit, and vLLM's default max_logprobs


class TokenLogprob(NamedTuple):
    token_id: int
    logprob: float
    rank: int
    top: list[tuple[int, float]]  # (token_id, logprob), most likely first; N entries


class LogprobsGPU(NamedTuple):
    rows: list[int]          # which rows of the batch these are (into the sampler's R rows)
    logprob: torch.Tensor    # [L] fp32
    rank: torch.Tensor       # [L] int64
    top_ids: torch.Tensor    # [L, N_max] int64
    top_lp: torch.Tensor     # [L, N_max] fp32


@torch.no_grad()
def compute_logprobs(logits: torch.Tensor, tokens: torch.Tensor, params) -> LogprobsGPU | None:
    """logits: the RAW logits [R, V] (model dtype), tokens: [R] sampled ids. None if no row asks."""
    rows = [i for i, p in enumerate(params) if p.logprobs is not None]
    if not rows:
        return None
    n_max = max(params[i].logprobs for i in rows)
    if len(rows) == logits.shape[0]:
        x, tok = logits, tokens
    else:
        idx = torch.tensor(rows, pin_memory=True).to(logits.device, non_blocking=True)
        x, tok = logits.index_select(0, idx), tokens.index_select(0, idx)
    # One pass per row in our kernel: logsumexp in fp32 and the rank, no [L, V] log_softmax
    # matrix (qengine/kernels/logprobs.py).
    lse, rank = lse_and_rank(x, tok)
    tok_lp = x.gather(1, tok.unsqueeze(1)).squeeze(1).float() - lse
    if n_max:
        # topk on the raw logits: the same order as on log_softmax, half the bytes in bf16.
        top_x, top_ids = torch.topk(x, n_max, dim=-1, sorted=True)
        top_lp = top_x.float() - lse.unsqueeze(1)
    else:
        top_lp = lse.new_empty(len(rows), 0)
        top_ids = tok.new_empty(len(rows), 0)
    return LogprobsGPU(rows, tok_lp, rank, top_ids, top_lp)


def to_host(lg: LogprobsGPU, tokens: list[int], params) -> dict[int, TokenLogprob]:
    """GPU results -> {row: TokenLogprob}. Call after the step's sync; .tolist() then copies."""
    lp, rank, ids, tlp = lg.logprob.tolist(), lg.rank.tolist(), lg.top_ids.tolist(), lg.top_lp.tolist()
    out = {}
    for j, i in enumerate(lg.rows):
        n = params[i].logprobs
        out[i] = TokenLogprob(tokens[i], lp[j], rank[j], list(zip(ids[j][:n], tlp[j][:n])))
    return out
