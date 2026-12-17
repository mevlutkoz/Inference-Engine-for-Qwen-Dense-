"""Greedy generation WITH a KV cache: one prefill, then one token per decode step.

    prefill:  [p0 p1 ... p22]  -> K/V of 23 positions stored, logits of p22 -> t0
    decode 1: [t0]             -> K/V of position 23 stored, attends to 0..23 -> t1
    decode 2: [t1]             -> K/V of position 24 stored, attends to 0..24 -> t2

Prefill is compute-heavy (many tokens at once); decode is memory-bound (one token, but every
weight and the whole cache are read). Splitting them is the first thing every engine does.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import torch

from qengine.cache.kv_cache import KVCache
from qengine.engine.cuda_graph import decode_graph
from qengine.engine.naive_generate import GenerationResult


@torch.no_grad()
def generate(
    model,
    kv_cache: KVCache,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_token_ids: frozenset[int] | set[int],
    ignore_eos: bool = False,
    keep_logits: bool = False,
    on_token: Callable[[int], None] | None = None,
) -> GenerationResult:
    """step_seconds[0] is prefill + first token (TTFT); the rest are decode steps (TPOT).
    on_token(token_id) is called after each step's time is recorded (for streaming output), so
    it is not part of the measured step time."""
    device = kv_cache.k.device
    rope = model.model.rotary_emb
    if rope.cos_table is None or rope.cos_table.shape[0] < kv_cache.max_len:
        rope.precompute(kv_cache.max_len, kv_cache.k.dtype)  # once per engine, not per step
    res = GenerationResult(prompt_len=len(prompt_ids), tokens=[], stopped_on_eos=False)
    ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)  # one host->device copy, at prefill
    pos = 0  # number of positions already in the cache
    use_graph = model.engine is not None and model.engine.cuda_graph
    for step in range(max_new_tokens):
        if use_graph and step > 0:
            # Decode by graph replay (prefill, step 0, stays eager: its length varies).
            t0 = time.perf_counter()
            if step == 1:
                graph = decode_graph(model, kv_cache, ids, pos)  # captured once per (model, cache)
                planned = None
            if planned != pos + 1:
                graph.plan(pos + 1)  # first step, or the look-ahead below was skipped
            graph.replay()
            planned = None
            if step + 1 < max_new_tokens and pos + 2 <= kv_cache.max_len:
                # Plan the NEXT step now, while the GPU runs this one (CPU work off the
                # critical path). If EOS stops us, this plan is simply unused.
                graph.plan(pos + 2)
                planned = pos + 2
            next_id = int(graph.ids)  # the per-step sync: host needs the token for EOS
            res.step_seconds.append(time.perf_counter() - t0)
            if keep_logits:
                res.step_logits.append(graph.logits[0].float().cpu())
            pos += 1
            res.tokens.append(next_id)
            if on_token is not None:
                on_token(next_id)
            if next_id in eos_token_ids and not ignore_eos:
                res.stopped_on_eos = True
                break
            continue
        t0 = time.perf_counter()
        # The cache is simply overwritten from position 0 on a new prompt: no clearing needed,
        # attention only ever reads positions < pos + len(ids).
        logits = model(ids, last_only=True, kv_cache=kv_cache, start_pos=pos)[0]
        next_gpu = torch.argmax(logits).view(1)  # stays on the GPU: it is the next step's input
        next_id = int(next_gpu)  # the host needs it for EOS / output; this is the per-step sync
        res.step_seconds.append(time.perf_counter() - t0)
        if keep_logits:
            res.step_logits.append(logits.float().cpu())
        pos += ids.shape[0]
        res.tokens.append(next_id)
        if on_token is not None:
            on_token(next_id)
        if next_id in eos_token_ids and not ignore_eos:
            res.stopped_on_eos = True
            break
        ids = next_gpu  # no host->device copy in decode
    return res
