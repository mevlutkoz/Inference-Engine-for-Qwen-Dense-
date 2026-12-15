"""Greedy generation WITHOUT a KV cache (phase 1 reference loop).

Every step runs the whole sequence (prompt + everything generated so far) through the model
and keeps only the last position's logits:

    step 1:  [p0 p1 ... p19]            -> t0
    step 2:  [p0 p1 ... p19 t0]         -> t1      (p0..p19 recomputed again)
    step 3:  [p0 p1 ... p19 t0 t1]      -> t2      (and again)

The keys/values of old tokens never change, so all that recomputation is wasted work. Step n
costs O(prompt + n) for the linear layers and O((prompt + n)^2) for attention. Phase 2's KV
cache stores K/V once and makes each step process a single new token.

This loop is deliberately simple: it is the ground truth the fast engine is compared to.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


@dataclass
class GenerationResult:
    prompt_len: int
    tokens: list[int]                  # generated ids (includes the EOS id if one was produced)
    stopped_on_eos: bool
    step_seconds: list[float] = field(default_factory=list)
    step_logits: list[torch.Tensor] = field(default_factory=list)  # fp32 on CPU, if requested


@torch.no_grad()
def greedy_generate(
    model,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_token_ids: frozenset[int] | set[int],
    keep_logits: bool = False,
) -> GenerationResult:
    device = next(model.parameters()).device
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    res = GenerationResult(prompt_len=len(prompt_ids), tokens=[], stopped_on_eos=False)
    for _ in range(max_new_tokens):
        t0 = time.perf_counter()
        logits = model(ids, last_only=True)[0]  # [vocab]; positions 0..len-1 recomputed
        # Greedy = take the highest score. Ties resolve to the lowest id (torch.argmax), the same
        # rule HF uses, so an exact tie cannot cause a divergence.
        next_id = int(torch.argmax(logits))
        torch.cuda.synchronize()  # int() already syncs; explicit so step timing is honest
        res.step_seconds.append(time.perf_counter() - t0)
        if keep_logits:
            res.step_logits.append(logits.float().cpu())
        res.tokens.append(next_id)
        if next_id in eos_token_ids:
            res.stopped_on_eos = True
            break
        ids = torch.cat([ids, ids.new_tensor([next_id])])
    return res
