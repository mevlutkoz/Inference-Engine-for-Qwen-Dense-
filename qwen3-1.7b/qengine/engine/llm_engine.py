"""The engine loop: requests in, tokens out (phase 3, sub-step 3).

    add_request()  -> waiting queue
    step():  scheduler.schedule()  -> which requests, how many new tokens each
             runner.forward()      -> one forward pass over all of them (paged KV cache)
             sampler               -> one token per request that reached its end (phase 4)
             scheduler.update()    -> advance, finish, free blocks

Requests can be added between any two steps (continuous batching): a new request joins the
running batch at the next step instead of waiting for the current batch to finish.
"""

from __future__ import annotations

import torch

from qengine.cache.paged_kv_cache import PagedKVCache
from qengine.engine.model_runner import ModelRunner, StepRequest
from qengine.engine.request import Request, RequestStatus, SamplingParams
from qengine.engine.scheduler import Scheduler
from qengine.sampling.logprobs import compute_logprobs, to_host
from qengine.tokenizer.detokenizer import IncrementalDetokenizer
from qengine.sampling.sampler import Sampler


class LLMEngine:
    def __init__(self, model, eos_token_ids=frozenset(), num_blocks: int | None = None,
                 max_batched_tokens: int = 2048, max_num_seqs: int = 64, max_model_len: int | None = None,
                 gpu_memory_utilization: float = 0.90, enable_prefix_caching: bool = True, tokenizer=None,
                 detokenize: bool = True, kv_cache_dtype: torch.dtype | None = None, speculative=None):
        """kv_cache_dtype (phase 6): torch.float8_e4m3fn stores K/V in E4M3 (half the bytes,
        about twice the tokens); None = the model dtype.
        speculative (phase 7): a SpecConfig; decode-only steps then propose and verify several
        tokens per request (qengine/spec_decode)."""
        dtype = model.model.embed_tokens.weight.dtype
        kv_dtype = kv_cache_dtype or dtype
        if kv_dtype != dtype and model.engine is not None and model.engine.batch_invariant:
            raise ValueError("an FP8 KV cache is not supported with batch_invariant=True "
                             "(its Triton attention kernel reads the model dtype)")
        dev = next(model.parameters()).device
        use_graphs = model.engine is not None and model.engine.cuda_graph
        self.memory: dict = {}
        self.spec = None
        graph_max = max_num_seqs
        model.model.disable_aux()  # EAGLE-3 (below) turns the taps on again for its engine
        if speculative is not None:
            from qengine.spec_decode.decoder import GRAPH_ROWS, SpeculativeDecoder

            if max_num_seqs > GRAPH_ROWS:
                raise ValueError(f"speculative decoding needs max_num_seqs <= {GRAPH_ROWS}")
            # Loaded first: the draft's weights must count as "in use" when the pool is sized.
            self.spec = SpeculativeDecoder(speculative, model, max_batched_tokens)
            graph_max = GRAPH_ROWS  # verify steps use up to 64 rows whatever the request count
        if num_blocks is None:
            # Sized by measurement (vLLM's profile run), with the real runner so that its
            # FlashInfer workspaces and buffers are counted: whatever weights, runner, worst-case
            # activations and CUDA graphs leave of total x utilization goes to the KV pool.
            reserve = (self._measure_graph_memory(model, max_batched_tokens, graph_max, kv_dtype)
                       if use_graphs else 0)
            if use_graphs and self.spec is not None and self.spec.draft is not None:
                reserve += self._measure_graph_memory(self.spec.draft, max_batched_tokens, graph_max)
            scratch = PagedKVCache(model.cfg, max_batched_tokens // 16 + 2, dev, dtype, kv_dtype=kv_dtype)
            self.runner = ModelRunner(model, scratch, max_batched_tokens, max_model_len)
            self.memory = self._profile(model, max_batched_tokens, reserve, gpu_memory_utilization, kv_dtype)
            num_blocks = self.memory["num_blocks"]
            if self.spec is not None and self.spec.draft is not None:
                # Every block exists twice, target K/V and draft K/V (same block ids): split the
                # budget in proportion (EAGLE-3: 1 layer, +3.6%; Qwen3-0.6B: 28 layers, x2).
                tb = self.cache_block_bytes(model, kv_dtype)
                num_blocks = int(num_blocks * tb / (tb + self.spec.draft_block_bytes))
                self.memory["num_blocks"] = num_blocks
            del scratch
        else:
            self.runner = None
        self.cache = PagedKVCache(model.cfg, num_blocks, dev, dtype, kv_dtype=kv_dtype)
        if self.runner is None:
            self.runner = ModelRunner(model, self.cache, max_batched_tokens, max_model_len)
        else:
            self.runner.set_cache(self.cache)
        if self.runner.cuda_graph:
            self.runner.capture_all(graph_max)  # at startup, like vLLM: no capture stalls later
        if self.spec is not None:
            self.spec.attach(num_blocks, self.runner.max_model_len, self.runner.cuda_graph)
        self.scheduler = Scheduler(self.cache.pool, max_batched_tokens, max_num_seqs, self.runner.max_model_len,
                                   enable_prefix_caching)
        self.eos_token_ids = frozenset(eos_token_ids)
        # With a tokenizer every request gets an IncrementalDetokenizer: text, streaming chunks
        # and stop strings. Without one, the engine is token-only (phases 1-3).
        # detokenize=False (the engine core process of phase 5): the tokenizer is kept for
        # XGrammar only; text and stop strings are the API process's job (vLLM V1 split), so
        # stop strings are accepted here and ignored.
        self.tokenizer = tokenizer
        self.detokenize = detokenize and tokenizer is not None
        self.requests: dict[str, Request] = {}  # unfinished requests by id (for abort)
        self.last_sampled: list[tuple[Request, int]] = []  # (request, token) of the last step
        # (request, tokens) of the last step: one token each, or several in a speculative step
        self.last_emitted: list[tuple[Request, list[int]]] = []
        self.vocab_size = model.cfg.vocab_size
        self._grammar = None  # GrammarBackend, created by the first structured request
        # Benchmark switch: False waits for the forward pass before filling the grammar
        # bitmasks, i.e. no CPU/GPU overlap (to measure what the overlap saves).
        self.grammar_overlap = True
        self.sampler = Sampler(model.cfg.vocab_size, dev, max_num_seqs)
        self.num_steps = 0

    @staticmethod
    def cache_block_bytes(model, kv_dtype) -> int:
        from qengine.cache.paged_kv_cache import bytes_per_block

        return bytes_per_block(model.cfg, kv_dtype or model.model.embed_tokens.weight.dtype)

    def _profile(self, model, T: int, reserve: int, utilization: float, kv_dtype=None) -> dict:
        """Run the worst step the scheduler can issue on the scratch cache: one prefill filling the
        token budget next to 1-token requests (they take the decode kernels), then measure."""
        from qengine.cache.paged_kv_cache import SequenceBlocks, kv_budget

        dev = self.runner.device
        pool = self.runner.cache.pool
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        weights = torch.cuda.memory_allocated(dev)
        n_dec = min(63, T // 2)
        big = SequenceBlocks()
        big.grow(pool, T - n_dec)
        small = SequenceBlocks()
        small.grow(pool, 1)
        reqs = [StepRequest(big, [1000] * (T - n_dec), 0)] + [StepRequest(small, [5], 0)] * n_dec
        torch.cuda.synchronize(dev)
        before = torch.cuda.memory_reserved(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        for _ in range(2):  # the second run sees the steady state (lazily created buffers exist)
            self.runner.forward(reqs).argmax(-1).tolist()
        torch.cuda.synchronize(dev)
        activations = torch.cuda.max_memory_reserved(dev) - before
        big.free(pool)
        small.free(pool)
        self.runner.cache = None  # drop the scratch cache's memory before reading what stays
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(dev)
        in_use = total - free
        return kv_budget(model, total, in_use, weights, in_use - torch.cuda.memory_reserved(dev),
                         activations, reserve, utilization, kv_dtype)

    @staticmethod
    def _measure_graph_memory(model, max_batched_tokens: int, max_num_seqs: int, kv_dtype=None) -> int:
        """Device memory the decode CUDA graphs will take (their private memory pool, the
        driver's graph objects, FlashInfer's per-wrapper buffers): capture them all once on a
        2-block cache, read the driver's free memory before and after, throw them away. The KV
        pool is then sized with this much held back; the real graphs are captured after the
        pool exists (they bake in its address). Measured for Qwen3-1.7B: ~300 MiB."""
        import gc

        dev = next(model.parameters()).device
        tiny = PagedKVCache(model.cfg, 2, dev, model.model.embed_tokens.weight.dtype, kv_dtype=kv_dtype)
        runner = ModelRunner(model, tiny, max_batched_tokens, cuda_graph=True)
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        free0, _ = torch.cuda.mem_get_info(dev)
        runner.capture_all(max_num_seqs)
        torch.cuda.synchronize(dev)
        free1, _ = torch.cuda.mem_get_info(dev)
        del runner, tiny
        gc.collect()
        torch.cuda.empty_cache()
        return free0 - free1

    def add_request(self, prompt_ids: list[int], params: SamplingParams | None = None,
                    request_id: str | None = None) -> Request:
        req = Request(prompt_ids, params or SamplingParams(), self.eos_token_ids, self.cache.block_size, request_id)
        if req.request_id in self.requests:
            raise ValueError(f"request id {req.request_id!r} is already in use")
        if self.detokenize:
            req.detok = IncrementalDetokenizer(self.tokenizer, req.params)
        elif self.tokenizer is None and (req.params.stop or req.params.structured):
            raise ValueError("stop strings and structured output need an engine with a tokenizer")
        if self.spec is not None:
            from qengine.spec_decode.decoder import unsupported

            bad = unsupported(req.params)
            if bad:
                raise ValueError(f"speculative decoding does not support {', '.join(bad)}")
        if req.params.structured:
            if self._grammar is None:  # built on first use: importing xgrammar alone takes ~4 s
                from qengine.sampling.structured import GrammarBackend
                self._grammar = GrammarBackend(self.tokenizer, self.vocab_size, self.scheduler.max_num_seqs)
            req.matcher = self._grammar.matcher(req.params)
        self.scheduler.add(req)
        self.requests[req.request_id] = req
        return req

    def fit_max_model_len(self, explicit: bool) -> int:
        """Make max_model_len fit the KV pool: a single request may need the whole context, and
        the scheduler refuses requests that could never fit. With an explicit max_model_len that
        is too large this is a configuration error (vLLM refuses to start the same way);
        otherwise the limit is lowered to the pool's capacity. Lowering is safe: RoPE tables
        and buffers were built for the larger value."""
        cap = self.cache.pool.num_blocks * self.cache.block_size
        if self.runner.max_model_len > cap:
            if explicit:
                raise ValueError(f"max_model_len={self.runner.max_model_len} needs more KV cache than the "
                                 f"pool holds ({cap} tokens): lower it or raise gpu_memory_utilization")
            self.runner.max_model_len = self.scheduler.max_model_len = cap
        return self.runner.max_model_len

    def abort(self, request_ids) -> list[Request]:
        """Cancel requests (a client went away, or the API process found a stop string).

        Waiting or preempted requests hold no blocks and just leave the queue; running ones
        give their blocks back (full blocks stay in the prefix cache, LRU, like any finished
        request). Their penalty slots are released. Unknown ids are ignored: the request may
        have finished in the step that ran while the abort message was on its way."""
        aborted = []
        for rid in request_ids:
            req = self.requests.pop(rid, None)
            if req is None:
                continue
            self.scheduler.abort(req)
            self.sampler.release(rid)
            req.matcher = None
            aborted.append(req)
        return aborted

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    @torch.no_grad()
    def step(self) -> list[Request]:
        """One forward pass. Returns the requests that finished in it."""
        out = self.scheduler.schedule()
        if not out.scheduled:
            raise RuntimeError("nothing could be scheduled (a request larger than the KV pool?)")
        if self.spec is not None and not out.preempted and all(
                n == 1 and r.num_computed + 1 == r.num_tokens for r, n in out.scheduled):
            # Decode-only step: propose + verify (phase 7).
            finished = self.spec.step(self, out)
            self.num_steps += 1
            for r in finished:
                self.requests.pop(r.request_id, None)
            return finished
        starts = [r.num_computed for r, _ in out.scheduled]
        reqs = [StepRequest(r.seq, r.token_ids[r.num_computed:r.num_computed + n], r.num_computed)
                for r, n in out.scheduled]
        logits = self.runner.forward(reqs)
        # Only rows whose request reaches its last token produce a token; a chunk in the middle
        # of a prompt does not, and must not consume randomness or sampler work.
        rows = [i for i, (r, n) in enumerate(out.scheduled) if r.num_computed + n == r.num_tokens]
        sampled: list[int | None] = [None] * len(out.scheduled)
        if rows:
            sel = logits if len(rows) == len(out.scheduled) else logits[rows]
            reqs_s = [out.scheduled[i][0] for i in rows]
            # Output index of the token being sampled: the seeded noise is keyed by it, and it is
            # the same when a preempted request is recomputed.
            ps = [r.params for r in reqs_s]
            # Structured output: the forward pass above is only queued on the GPU, so this CPU
            # work runs while it computes. The mask depends only on tokens already accepted.
            g_rows = [j for j, r in enumerate(reqs_s) if r.matcher is not None]
            bitmask = None
            if g_rows:
                if not self.grammar_overlap:
                    torch.cuda.synchronize(sel.device)
                bm = self._grammar.fill([reqs_s[j].matcher for j in g_rows], g_rows, len(reqs_s))
                bitmask = (bm.to(sel.device, non_blocking=True), g_rows)
            tokens = self.sampler(sel, ps, [len(r.output_ids) for r in reqs_s], reqs_s, bitmask)
            # Raw logprobs: from sel, the model's logits (the sampler never modifies them).
            lg = compute_logprobs(sel, tokens, ps)
            tok_list = tokens.tolist()  # the per-step sync: the host needs the tokens
            for i, t in zip(rows, tok_list):
                sampled[i] = t
            for j in g_rows:
                # A masked token can never be sampled, so a rejection here is a bug, not bad luck.
                if not reqs_s[j].matcher.accept_token(tok_list[j]):
                    raise RuntimeError(f"grammar rejected sampled token {tok_list[j]} (request {reqs_s[j].request_id})")
            if lg is not None:  # queued before the sync above, so these copies wait for nothing
                for j, entry in to_host(lg, tok_list, ps).items():
                    reqs_s[j].logprobs.append(entry)
            for j, i in enumerate(rows):
                r = out.scheduled[i][0]
                if r.params.keep_logits:
                    r.step_logits.append(sel[j].float().cpu())
        self.num_steps += 1
        self.last_step_tokens = [n for _, n in out.scheduled]  # for benchmarks: what this step ran
        finished = self.scheduler.update(out, sampled)
        for (r, _), t in zip(out.scheduled, sampled):
            # The grammar accepted a stop token: the output is complete. Usually that token is
            # EOS and update() already finished the request; with ignore_eos it did not.
            if t is not None and r.matcher is not None and r.matcher.is_terminated() \
                    and r.status != RequestStatus.FINISHED:
                self.scheduler.finish(r, "eos")
                finished.append(r)
        self.last_sampled = [(r, t) for (r, _), t in zip(out.scheduled, sampled) if t is not None]
        self.last_emitted = [(r, [t]) for r, t in self.last_sampled]
        if self.detokenize:
            done = set(map(id, finished))
            for (r, _), t in zip(out.scheduled, sampled):
                if t is None:
                    continue  # a mid-prompt chunk: nothing sampled for it this step
                stop = r.detok.update(t, stop_terminated=r.finish_reason in ("eos", "stop"))
                if stop is not None:
                    r.stop_reason = stop
                    if id(r) in done:  # it hit max_new_tokens on the same token: the stop wins
                        r.finish_reason = "stop"
                    else:
                        self.scheduler.finish(r, "stop")
                        finished.append(r)
        if self.spec is not None:  # proposers follow the target (draft catch-up, EAGLE hidden rows)
            self.spec.after_normal_step(out.scheduled, starts, self.runner.last_offsets)
        for r in finished:
            self.sampler.release(r.request_id)  # its penalty slot, if it had one
            self.requests.pop(r.request_id, None)
        return finished

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams] | None = None
                 ) -> list[Request]:
        """Add all prompts, run until every one is finished; results in prompt order."""
        plist = params if isinstance(params, list) else [params] * len(prompts)
        reqs = [self.add_request(p, sp) for p, sp in zip(prompts, plist)]
        while self.has_unfinished():
            self.step()
        return reqs
