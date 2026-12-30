"""Continuous-batching scheduler with a token budget and chunked prefill (phase 3, sub-step 3).

Same policy as vLLM V1. Every step:

    budget = max_batched_tokens
    1. RUNNING requests, oldest first: each gets its pending tokens (1 for a decode, the next
       chunk for a prompt), capped by what is left of the budget. If the block pool cannot hold
       them, PREEMPT the newest running request (free its blocks, back to the front of the
       waiting queue, recompute later) and try again.
    2. Only if nobody was preempted: admit WAITING requests (oldest first) while budget, blocks
       and max_num_seqs allow. A long prompt simply gets a partial chunk now and the rest in
       later steps (chunked prefill); decodes of running requests are never delayed by it.

    budget 512, running: A, B decoding; waiting: C (900-token prompt)
    step 1:  A 1 | B 1 | C 0..509          (C's chunk fills the budget)
    step 2:  A 1 | B 1 | C 510..899  -> C samples its first token
    step 3:  A 1 | B 1 | C 1

Why preempt the NEWEST: it has done the least work, so recomputing it costs least, and old
requests are guaranteed to make progress (no request can starve forever).
Why recompute instead of swapping to CPU RAM: no PCIe traffic and no CPU block pool; the
recompute is one prefill (fast on a GPU), and prefix caching (sub-step 4) will often find most
of its blocks still cached.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from qengine.cache.block_pool import BlockPool
from qengine.engine.request import Request, RequestStatus


@dataclass
class SchedulerOutput:
    scheduled: list[tuple[Request, int]] = field(default_factory=list)  # (request, new tokens)
    preempted: list[Request] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return sum(n for _, n in self.scheduled)


class Scheduler:
    def __init__(self, pool: BlockPool, max_batched_tokens: int = 2048, max_num_seqs: int = 64,
                 max_model_len: int = 40960, enable_prefix_caching: bool = True):
        self.pool = pool
        self.max_batched_tokens = max_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []  # admission order = priority (oldest first)
        self.num_preemptions = 0
        self.enable_prefix_caching = enable_prefix_caching
        self.prefix_query_tokens = 0  # tokens of admitted requests looked up in the cache
        self.prefix_hit_tokens = 0    # ... of which found there (not recomputed)

    def add(self, req: Request) -> None:
        # A request that cannot fit even with the whole pool to itself would wait forever.
        worst = min(req.prompt_len + req.params.max_new_tokens, self.max_model_len)
        if req.seq.blocks_needed(worst) > self.pool.num_blocks:
            raise ValueError(f"request needs up to {worst} positions, the KV pool holds "
                             f"{self.pool.num_blocks * req.seq.block_size}")
        if req.prompt_len >= self.max_model_len:
            raise ValueError(f"prompt of {req.prompt_len} tokens, max_model_len={self.max_model_len}")
        self.waiting.append(req)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, req: Request) -> None:
        req.seq.free(self.pool)
        req.num_computed = 0  # its K/V is gone: prompt + generated tokens are recomputed later
        req.num_registered = 0  # (its full blocks stay cached in the pool until evicted)
        req.status = RequestStatus.WAITING
        req.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(req)  # first in line when memory frees up

    def schedule(self) -> SchedulerOutput:
        out = SchedulerOutput()
        budget = self.max_batched_tokens
        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(req.num_pending, budget)
            while req.seq.blocks_needed(req.num_computed + n) > self.pool.num_free:
                victim = self.running.pop()  # the newest running request
                self._preempt(victim)
                out.preempted.append(victim)
                if victim is req:
                    break
            if req.status is not RequestStatus.RUNNING:
                break  # req preempted itself: it was the last running one, nothing after it
            req.seq.grow(self.pool, req.num_computed + n)
            out.scheduled.append((req, n))
            budget -= n
            i += 1
        if out.preempted:
            return out  # memory is short: admitting new work now would only preempt again
        while self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            req = self.waiting[0]
            bs = req.seq.block_size
            hits = []
            if self.enable_prefix_caching:
                hits = self.pool.lookup(req.ensure_hashes(req.num_tokens // bs))
                # Never take the WHOLE sequence from the cache: the last token must be computed,
                # its logits choose the next token.
                while hits and len(hits) * bs >= req.num_tokens:
                    hits.pop()
            start = len(hits) * bs
            n = min(req.num_tokens - start, budget)
            new_blocks = -(-(start + n) // bs) - len(hits)
            # Free cache hits (ref 0) sit in the free queue: taking them shrinks what is free.
            if new_blocks > self.pool.num_free - sum(1 for b in hits if b.ref_cnt == 0):
                break  # FCFS: do not let younger requests overtake the head of the queue
            self.waiting.popleft()
            self.pool.touch(hits)
            req.seq.blocks = list(hits)
            req.num_computed = start          # the hit blocks' K/V is already there
            req.num_registered = len(hits)    # ... and they are registered already
            if self.enable_prefix_caching:
                self.prefix_query_tokens += req.num_tokens
                self.prefix_hit_tokens += start
            if req.num_cached_tokens is None:  # first admission only: what the client is billed
                req.num_cached_tokens = start
            req.seq.grow(self.pool, req.num_computed + n)
            req.status = RequestStatus.RUNNING
            self.running.append(req)
            out.scheduled.append((req, n))
            budget -= n
        return out

    def update(self, out: SchedulerOutput, sampled: list[int | None]) -> list[Request]:
        """Advance the scheduled requests after the forward pass. sampled[i] is the token chosen
        from scheduled request i's last new token (ignored for a mid-prompt chunk). Returns the
        requests that finished this step (their blocks are already freed)."""
        finished = []
        for (req, n), tok in zip(out.scheduled, sampled):
            req.num_computed += n
            self.register_full_blocks(req)
            if req.num_computed < req.num_tokens:
                continue  # a chunk in the middle of the (re)prefill: nothing sampled
            reason = self.append_token(req, tok)
            if reason is not None:
                self.finish(req, reason)
                finished.append(req)
        return finished

    def register_full_blocks(self, req: Request) -> None:
        """Blocks that are now completely filled (positions < num_computed) become findable by
        later requests (prefix caching)."""
        if self.enable_prefix_caching:
            full = req.num_computed // req.seq.block_size
            if full > req.num_registered:
                req.ensure_hashes(full)
                for i in range(req.num_registered, full):
                    self.pool.cache_block(req.seq.blocks[i], req.block_hashes[i])
                req.num_registered = full

    def append_token(self, req: Request, tok: int) -> str | None:
        """Append one generated token; returns the finish reason it causes, or None. (Phase 7:
        a speculative step appends several tokens and stops at the first reason.)"""
        req.token_ids.append(tok)
        p = req.params
        if tok in req.eos_token_ids and not p.ignore_eos:
            return "eos"
        if tok in p.stop_token_ids:
            req.stop_reason = tok
            return "stop"
        if len(req.output_ids) >= p.max_new_tokens:
            return "length"
        if req.num_tokens >= self.max_model_len:
            return "max_model_len"
        return None

    def finish(self, req: Request, reason: str) -> None:
        """End a running request now (also for a stop string found after update): its blocks
        go back to the pool."""
        req.finish_reason = reason
        req.status = RequestStatus.FINISHED
        req.seq.free(self.pool)
        self.running.remove(req)

    def abort(self, req: Request) -> None:
        """Remove a request wherever it is. A WAITING request (never admitted, or preempted)
        holds no blocks; a RUNNING one is finished like any other."""
        if req.status is RequestStatus.RUNNING:
            self.finish(req, "abort")
        elif req.status is RequestStatus.WAITING:
            self.waiting.remove(req)
            req.finish_reason = "abort"
            req.status = RequestStatus.FINISHED
