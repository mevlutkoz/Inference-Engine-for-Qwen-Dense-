"""Greedy generation for a fixed set of requests through the ModelRunner (phase 3, sub-step 2).

All requests start together; each step runs, for every unfinished request, either its next
prompt chunk (at most chunk_size tokens) or its one decode token. This is a stand-in for the
scheduler of sub-step 3 (arrivals, token budget, preemption): enough to test batched forward
passes, mixed prefill + decode steps and chunked prefill.

    step 0:  A prefill 0..15 | B prefill 0..15 | C prefill 0..2 (C's prompt done -> token 0)
    step 1:  A prefill 16..31| B prefill 16..20 (done) | C decode
    step 2:  A prefill 32..39 (done) | B decode | C decode
    step 3:  A decode | B decode | C decode ...
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from qengine.cache.paged_kv_cache import SequenceBlocks
from qengine.engine.model_runner import ModelRunner, StepRequest


@dataclass
class BatchResult:
    tokens: list[int] = field(default_factory=list)
    step_logits: list[torch.Tensor] = field(default_factory=list)  # fp32, CPU, one per sampled token
    stopped_on_eos: bool = False


def generate_batch(runner: ModelRunner, prompts: list[list[int]], max_new_tokens: int,
                   eos_token_ids: frozenset[int] | set[int] = frozenset(), ignore_eos: bool = False,
                   chunk_size: int | None = None, keep_logits: bool = False) -> list[BatchResult]:
    pool = runner.cache.pool
    seqs = [SequenceBlocks(runner.cache.block_size) for _ in prompts]
    done_prefill = [0] * len(prompts)       # prompt tokens already in the cache
    results = [BatchResult() for _ in prompts]
    active = set(range(len(prompts)))
    try:
        while active:
            step, owners = [], []
            for i in sorted(active):
                p, res = prompts[i], results[i]
                if done_prefill[i] < len(p):
                    n = len(p) - done_prefill[i] if chunk_size is None else min(chunk_size, len(p) - done_prefill[i])
                    tokens, start = p[done_prefill[i]:done_prefill[i] + n], done_prefill[i]
                else:  # decode: the last sampled token goes in at the next position
                    tokens, start = [res.tokens[-1]], len(p) + len(res.tokens) - 1
                seqs[i].grow(pool, start + len(tokens))
                step.append(StepRequest(seqs[i], tokens, start))
                owners.append(i)
            logits = runner.forward(step)
            next_ids = logits.argmax(dim=-1).tolist()  # the per-step sync: the host needs the tokens
            for row, (i, r) in enumerate(zip(owners, step)):
                if done_prefill[i] < len(prompts[i]):
                    done_prefill[i] += len(r.tokens)
                    if done_prefill[i] < len(prompts[i]):
                        continue  # a chunk in the middle of the prompt: nothing sampled
                res = results[i]
                res.tokens.append(next_ids[row])
                if keep_logits:
                    res.step_logits.append(logits[row].float().cpu())
                if next_ids[row] in eos_token_ids and not ignore_eos:
                    res.stopped_on_eos = True
                    active.discard(i)
                elif len(res.tokens) >= max_new_tokens:
                    active.discard(i)
    finally:
        for s in seqs:  # every block goes back, also if something raised
            s.free(pool)
    return results
