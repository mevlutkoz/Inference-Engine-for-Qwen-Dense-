"""The engine loop: requests in, tokens out (phase 3, sub-step 3).

    add_request()  -> waiting queue
    step():  scheduler.schedule()  -> which requests, how many new tokens each
             runner.forward()      -> one forward pass over all of them (paged KV cache)
             argmax                -> greedy token per request (phase 4: real sampling)
             scheduler.update()    -> advance, finish, free blocks

Requests can be added between any two steps (continuous batching): a new request joins the
running batch at the next step instead of waiting for the current batch to finish.
"""

from __future__ import annotations

import torch

from qengine.cache.paged_kv_cache import PagedKVCache, profile_num_blocks
from qengine.engine.model_runner import ModelRunner, StepRequest
from qengine.engine.request import Request, SamplingParams
from qengine.engine.scheduler import Scheduler


class LLMEngine:
    def __init__(self, model, eos_token_ids=frozenset(), num_blocks: int | None = None,
                 max_batched_tokens: int = 2048, max_num_seqs: int = 64, max_model_len: int | None = None,
                 gpu_memory_utilization: float = 0.90, enable_prefix_caching: bool = True):
        dtype = model.model.embed_tokens.weight.dtype
        if num_blocks is None:  # measured: whatever memory the weights and activations leave
            num_blocks = profile_num_blocks(model, max_batched_tokens, gpu_memory_utilization)["num_blocks"]
        self.cache = PagedKVCache(model.cfg, num_blocks, next(model.parameters()).device, dtype)
        self.runner = ModelRunner(model, self.cache, max_batched_tokens, max_model_len)
        self.scheduler = Scheduler(self.cache.pool, max_batched_tokens, max_num_seqs, self.runner.max_model_len,
                                   enable_prefix_caching)
        self.eos_token_ids = frozenset(eos_token_ids)
        self.num_steps = 0

    def add_request(self, prompt_ids: list[int], params: SamplingParams | None = None,
                    request_id: str | None = None) -> Request:
        req = Request(prompt_ids, params or SamplingParams(), self.eos_token_ids, self.cache.block_size, request_id)
        self.scheduler.add(req)
        return req

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    @torch.no_grad()
    def step(self) -> list[Request]:
        """One forward pass. Returns the requests that finished in it."""
        out = self.scheduler.schedule()
        if not out.scheduled:
            raise RuntimeError("nothing could be scheduled (a request larger than the KV pool?)")
        reqs = [StepRequest(r.seq, r.token_ids[r.num_computed:r.num_computed + n], r.num_computed)
                for r, n in out.scheduled]
        logits = self.runner.forward(reqs)
        sampled = logits.argmax(dim=-1).tolist()  # the per-step sync: the host needs the tokens
        for row, (r, n) in enumerate(out.scheduled):
            if r.params.keep_logits and r.num_computed + n == r.num_tokens:
                r.step_logits.append(logits[row].float().cpu())
        self.num_steps += 1
        return self.scheduler.update(out, sampled)

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams] | None = None
                 ) -> list[Request]:
        """Add all prompts, run until every one is finished; results in prompt order."""
        plist = params if isinstance(params, list) else [params] * len(prompts)
        reqs = [self.add_request(p, sp) for p, sp in zip(prompts, plist)]
        while self.has_unfinished():
            self.step()
        return reqs
