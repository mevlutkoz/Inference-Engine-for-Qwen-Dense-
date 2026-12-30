"""Model runner: one forward pass over a batch of requests on the paged KV cache (phase 3,
sub-step 2).

A step mixes requests in different states. Example, 3 requests, T = 102 new tokens:

    request:      A decode (pos 40)   B decode (pos 17)   C prefill chunk (pos 0..99)
    reordered:    decodes first, then prefills (vLLM's FlashInfer backend does the same)
    input_ids     [ a40 | b17 | c0 c1 ... c99 ]
    positions     [ 40  | 17  | 0  1  ... 99  ]            -> RoPE rows
    slot_mapping  [ A's slot of 40 | B's of 17 | C's slots of 0..99 ]   -> where K/V are written
    logits_idx    [ 0, 1, 101 ]                            -> last token of each request

    every GEMM, norm and MLP:  one [102, hidden] batch (the weights are read ONCE for all three)
    attention:  q[0:2]   -> FlashInfer paged DECODE  over A's and B's block tables
                q[2:102] -> FlashInfer paged PREFILL over C's block table, causal

The caller (later the scheduler) decides which tokens run and makes sure every request's
blocks cover its new positions (SequenceBlocks.grow) before calling forward().
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from qengine.kernels.bi_attention import bi_paged_attention, build_programs, tokens_per_program
from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks, page_table_arrays
from qengine.engine.cuda_graph import capture_stream
from qengine.model.layers.attention import _fi

WORKSPACE_BYTES = 128 << 20  # per wrapper; FlashInfer's recommended split-KV scratch size
# Decode-only steps replay a CUDA graph captured for the smallest of these sizes >= the number of
# requests (padded). Dense at small sizes, where padding would be relatively expensive; vLLM and
# SGLang use similar lists.
GRAPH_BATCH_SIZES = (1, 2, 4, 8, 16, 24, 32, 48, 64)


@dataclass
class StepRequest:
    seq: SequenceBlocks   # the request's block table; must cover positions start .. start+len(tokens)-1
    tokens: list[int]     # the NEW tokens of this step: a prompt chunk, or the one last sampled token
    start: int            # position of tokens[0] = number of positions already in the cache


class BatchAttention:
    """What the attention layers need for one step (vLLM calls this "attention metadata").
    Built by the runner once per step, shared by all 28 layers."""

    def __init__(self, cache: PagedKVCache, slot_mapping: torch.Tensor, num_decode: int,
                 decode_wrapper, prefill_wrapper, invariant: "InvariantAttention | None" = None):
        self.cache = cache
        self.slot_mapping = slot_mapping      # GPU int64 [T]
        self.num_decode = num_decode          # the first num_decode tokens are decode queries
        self.decode_wrapper = decode_wrapper  # planned for this step, or None
        self.prefill_wrapper = prefill_wrapper
        self.invariant = invariant            # batch-invariant mode: one Triton kernel for all

    def attend(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        kv = self.cache.paged(layer)
        if self.invariant is not None:
            a = self.invariant
            return bi_paged_attention(q, kv[0], kv[1], a.positions, a.indptr, a.indices, a.programs,
                                      a.tokens, a.scale, out=out)
        nd = self.num_decode
        # Both kernels write into their own slice of one output tensor (no concatenation copy).
        c = self.cache
        # FP8 KV (phase 6): the kernels multiply the stored K/V by these factors (1.0 for now).
        # A bf16 cache passes none, so its calls stay exactly what they were before phase 6.
        sc = {"k_scale": c.k_scale, "v_scale": c.v_scale} if c.kv_dtype != c.dtype else {}
        if nd:
            self.decode_wrapper.run(q[:nd], kv, out=out[:nd], **sc)
        if nd < q.shape[0]:
            self.prefill_wrapper.run(q[nd:], kv, out=out[nd:], **sc)
        return out


class InvariantAttention:
    """Inputs of the batch-invariant attention kernel for one step (sub-step 6): token
    positions, each request's pages (CSR) and the program list, all on the GPU."""

    def __init__(self, positions, indptr, indices, programs, tokens: int, scale: float):
        self.positions, self.indptr, self.indices = positions, indptr, indices
        self.programs, self.tokens, self.scale = programs, tokens, scale


class _DecodeGraph:
    """One captured decode step for exactly B requests (phase 3, sub-step 5).

    Static GPU buffers the graph reads: ids, positions and slots (one [3, B] tensor, filled by a
    single copy per step) and FlashInfer's page-table buffers (filled by plan()). Rows beyond the
    real requests are padding: token 0 at position 0, writing its K/V to slot 0, which belongs to
    the null block (never handed out), and attending over that block only. Their logits are
    computed and thrown away; each row of every GEMM is independent, so they cannot affect the
    real rows' values."""

    def __init__(self, runner: "ModelRunner", B: int):
        dev = runner.device
        self.B = B
        self.inputs = torch.zeros(3, B, dtype=torch.int64, device=dev)  # ids, positions, slots
        # Page indices of the whole batch: up to one full block table per row. NOT "every block
        # once": with prefix caching a shared block is in the table of each request using it,
        # so the sum can exceed the pool (found in phase 5: 64 rows sharing a prefix overflowed
        # num_blocks + 1 + B). A request holds at most min(ceil(max_model_len / block_size),
        # num_blocks) distinct blocks; a padded row holds 1. vLLM's block table has the same
        # bound: [max_num_seqs, max_blocks_per_seq]. 64 rows x 2560 pages = 640 KB at most.
        bs = runner.cache.block_size
        per_row = min(-(-runner.max_model_len // bs), runner.cache.pool.num_blocks)
        max_pages = B * max(per_row, 1)
        self.indptr = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        self.indices = torch.zeros(max_pages, dtype=torch.int32, device=dev)
        self.last = torch.zeros(B, dtype=torch.int32, device=dev)
        self.wrapper = self.invariant = None
        if runner.batch_invariant:
            # Request i is program i (one token each); the page table is copied into
            # indptr/indices before every replay.
            tokens = tokens_per_program([1] * B, runner._group)
            progs = torch.tensor(build_programs([1] * B, tokens), dtype=torch.int32, device=dev)
            self.invariant = InvariantAttention(self.inputs[1], self.indptr, self.indices, progs,
                                                tokens, runner.scale)
        else:
            self.wrapper = _fi().BatchDecodeWithPagedKVCacheWrapper(
                runner._ws[0], "NHD", use_cuda_graph=True, use_tensor_cores=False,
                paged_kv_indptr_buffer=self.indptr, paged_kv_indices_buffer=self.indices,
                paged_kv_last_page_len_buffer=self.last)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.logits: torch.Tensor | None = None


class ModelRunner:
    def __init__(self, model, cache: PagedKVCache, max_batched_tokens: int = 2048,
                 max_model_len: int | None = None, cuda_graph: bool | None = None):
        self.model = model
        self.cache = cache
        self.max_batched_tokens = max_batched_tokens
        self.max_model_len = max_model_len or model.cfg.max_position_embeddings
        dev = cache.k.device
        self.device = dev
        # The model's activation dtype (queries, outputs, RoPE table): the cache's dtype field,
        # NOT cache.k.dtype, which is E4M3 for an FP8 KV cache (phase 6).
        self.dtype = cache.dtype
        # RoPE rows for every position a request may reach (Qwen3: 40960 x 128 x 2 tables, 20 MiB).
        model.model.rotary_emb.precompute(self.max_model_len, self.dtype)
        fi = _fi()
        # Two workspaces: both wrappers are planned for the same step, and a plan lives in its
        # workspace until the step has run.
        self._ws = [torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=dev) for _ in range(2)]
        # CUDA cores, not tensor cores: 2 query heads per KV head (measured in phase 2, sub-step 6).
        self.decode_wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(self._ws[0], "NHD", use_tensor_cores=False)
        self.prefill_wrapper = fi.BatchPrefillWithPagedKVCacheWrapper(self._ws[1], "NHD")
        # One pinned host buffer for the per-step int64 arrays: a single async copy per step.
        # Layout: [input_ids T | positions T | slot_mapping T | logits_indices R], R <= T.
        # (also holds a decode graph's 3 x B inputs, B <= 64, when the token budget is small)
        n = max(4 * max_batched_tokens, 3 * max(GRAPH_BATCH_SIZES))
        self._host = torch.empty(n, dtype=torch.int64, pin_memory=True)
        self._dev = torch.empty(n, dtype=torch.int64, device=dev)
        # The copy is asynchronous: before the host buffer is overwritten for the next step, the
        # previous step's copy must have finished (else the GPU could read the NEW step's ids).
        self._copied = torch.cuda.Event()
        self._copied.record()
        cfg = model.cfg
        self._heads = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        self.scale = cfg.head_dim ** -0.5
        self._group = cfg.num_attention_heads // cfg.num_key_value_heads
        self.batch_invariant = model.engine is not None and model.engine.batch_invariant
        if cuda_graph is None:
            cuda_graph = model.engine is not None and model.engine.cuda_graph
        self.cuda_graph = cuda_graph
        self.graphs: dict[int, _DecodeGraph] = {}
        # Where each request's first new token sits in the flat batch of the last forward(),
        # in the caller's order (phase 7: EAGLE reads the target's hidden rows of a request).
        self.last_offsets: list[int] = []
        self.graph_pool = torch.cuda.graph_pool_handle() if cuda_graph else None

    def set_cache(self, cache: PagedKVCache) -> None:
        """Point the runner at another KV cache (the engine profiles memory on a small scratch
        cache first). Only before graphs are captured: they bake in the cache's address."""
        if self.graphs:
            raise RuntimeError("decode graphs were captured for the old cache")
        # (self.cache may be None here: the engine drops the scratch cache before profiling.)
        if cache.dtype != self.dtype:
            raise ValueError(f"the new cache's model dtype {cache.dtype} is not the runner's {self.dtype}")
        self.cache = cache

    # ---------------- CUDA graphs for decode-only steps (sub-step 5) ----------------

    def _plan_graph(self, g: _DecodeGraph, tables: list[list[int]], lens: list[int]) -> None:
        pad = g.B - len(tables)
        indptr, indices, last = page_table_arrays(tables + [[0]] * pad, lens + [1] * pad, self.cache.block_size)
        if g.invariant is not None:  # stream-ordered copies into the buffers the graph reads
            g.indptr.copy_(indptr.to(self.device, non_blocking=True))
            g.indices[:indices.numel()].copy_(indices.to(self.device, non_blocking=True))
            return
        Hq, Hkv, D = self._heads
        g.wrapper.plan(indptr, indices, last, Hq, Hkv, D, self.cache.block_size,
                       q_data_type=self.dtype, kv_data_type=self.cache.kv_dtype, sm_scale=self.scale)

    def _graph_model_step(self, g: _DecodeGraph) -> torch.Tensor:
        batch = BatchAttention(self.cache, g.inputs[2], g.B, g.wrapper, None, g.invariant)
        return self.model(g.inputs[0], g.inputs[1], batch=batch)  # logits of all B rows

    @torch.no_grad()
    def capture(self, B: int) -> None:
        """Capture the decode step for B requests. The KV cache must already exist (the graph
        bakes in its address). Captures are made largest first by capture_all(), so smaller
        graphs reuse the shared memory pool instead of adding to it."""
        g = _DecodeGraph(self, B)
        self._plan_graph(g, [], [])  # all rows padding: a valid plan to warm up and capture with
        # Warm-up on a side stream (first-call work must not happen inside the capture). The
        # inputs are all zeros: K/V written to slot 0 of the null block, harmless.
        # One fixed stream for every warm-up and capture (see capture_stream: per-stream
        # FlashInfer workspaces would otherwise pile up, 40 MiB per new stream).
        side = capture_stream(self.device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._graph_model_step(g)
        torch.cuda.current_stream().wait_stream(side)
        g.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g.graph, pool=self.graph_pool, stream=side):
            g.logits = self._graph_model_step(g)
        self.graphs[B] = g

    def capture_all(self, max_batch: int = 64) -> None:
        for B in sorted((b for b in GRAPH_BATCH_SIZES if b <= max_batch), reverse=True):
            if B not in self.graphs:
                self.capture(B)

    def _bucket(self, R: int) -> int | None:
        return next((b for b in GRAPH_BATCH_SIZES if b >= R), None)

    def _graph_forward(self, reqs: list[StepRequest], B: int) -> torch.Tensor:
        if B not in self.graphs:
            self.capture(B)
        g = self.graphs[B]
        R = len(reqs)
        ids = [r.tokens[0] for r in reqs]
        pos = [r.start for r in reqs]
        slots = [r.seq.slot_mapping(r.start, r.start + 1)[0] for r in reqs]
        pad = [0] * (B - R)
        h = self._host
        self._copied.synchronize()
        h[:3 * B] = torch.tensor(ids + pad + pos + pad + slots + pad)
        g.inputs.view(-1).copy_(h[:3 * B], non_blocking=True)  # one copy for all three
        self._copied.record()
        self._plan_graph(g, [r.seq.block_ids() for r in reqs], [r.start + 1 for r in reqs])
        g.graph.replay()
        # A VIEW into the graph's static output: valid until the next replay of this graph.
        return g.logits[:R]

    @torch.no_grad()
    def forward(self, reqs: list[StepRequest], all_logits: bool = False) -> torch.Tensor:
        """Logits [len(reqs), vocab] of each request's last new token, in the order of reqs.
        all_logits=True (tests): logits of EVERY new token [T, vocab], in the reordered token
        order (decodes first), for teacher-forced accuracy checks.
        A decode-only step of <= 64 requests replays a CUDA graph; the result is then a view of
        the graph's output buffer, overwritten by the next replay (read or copy it first)."""
        if self.cuda_graph and not all_logits and all(len(r.tokens) == 1 for r in reqs):
            B = self._bucket(len(reqs))
            if B is not None:
                for r in reqs:
                    if r.start + 1 > self.max_model_len:
                        raise ValueError(f"request reaches {r.start + 1} positions, max_model_len={self.max_model_len}")
                self.last_offsets = list(range(len(reqs)))
                return self._graph_forward(reqs, B)
        bs = self.cache.block_size
        # Decodes first (one new token), then prefills; sorted() is stable, so the original
        # order is kept inside each group.
        order = sorted(range(len(reqs)), key=lambda i: len(reqs[i].tokens) != 1)
        num_decode = sum(1 for r in reqs if len(r.tokens) == 1)
        ids, pos, slots, last = [], [], [], []
        offsets = [0] * len(reqs)
        for i in order:
            r = reqs[i]
            n = len(r.tokens)
            offsets[i] = len(ids)
            if r.start + n > self.max_model_len:
                raise ValueError(f"request reaches {r.start + n} positions, max_model_len={self.max_model_len}")
            ids += r.tokens
            pos += range(r.start, r.start + n)
            slots += r.seq.slot_mapping(r.start, r.start + n)  # raises if blocks are missing
            last.append(len(ids) - 1)
        T, R = len(ids), len(reqs)
        self.last_offsets = offsets
        if all_logits:
            last, R = list(range(T)), T
        if T > self.max_batched_tokens:
            raise ValueError(f"{T} tokens in one step, max_batched_tokens={self.max_batched_tokens}")
        h = self._host
        self._copied.synchronize()  # almost always already done: the GPU copies in microseconds
        h[:T] = torch.tensor(ids)
        h[T:2 * T] = torch.tensor(pos)
        h[2 * T:3 * T] = torch.tensor(slots)
        h[3 * T:3 * T + R] = torch.tensor(last)
        d = self._dev[:3 * T + R]
        d.copy_(h[:3 * T + R], non_blocking=True)
        self._copied.record()
        input_ids, positions, slot_mapping, logits_idx = d[:T], d[T:2 * T], d[2 * T:3 * T], d[3 * T:]

        Hq, Hkv, D = self._heads
        dec = [reqs[i] for i in order[:num_decode]]
        pre = [reqs[i] for i in order[num_decode:]]
        if self.batch_invariant:
            # One kernel for decodes and prefills: no FlashInfer plan. Requests in `order`, so
            # each request's tokens are consecutive in the flat batch, as build_programs expects.
            ordered = dec + pre
            q_lens = [len(r.tokens) for r in ordered]
            indptr, indices, _ = page_table_arrays(
                [r.seq.block_ids() for r in ordered], [r.start + len(r.tokens) for r in ordered], bs)
            tokens = tokens_per_program(q_lens, self._group)
            progs = torch.tensor(build_programs(q_lens, tokens), dtype=torch.int32)
            inv = InvariantAttention(positions, indptr.to(self.device, non_blocking=True),
                                     indices.to(self.device, non_blocking=True),
                                     progs.to(self.device, non_blocking=True), tokens, self.scale)
            batch = BatchAttention(self.cache, slot_mapping, num_decode, None, None, inv)
            logits = self.model(input_ids, positions, batch=batch, logits_indices=logits_idx)
            return self._reorder(logits, order, R, all_logits)
        if dec:
            indptr, indices, lastlen = page_table_arrays(
                [r.seq.block_ids() for r in dec], [r.start + 1 for r in dec], bs)
            self.decode_wrapper.plan(indptr, indices, lastlen, Hq, Hkv, D, bs,
                                     q_data_type=self.dtype, kv_data_type=self.cache.kv_dtype, sm_scale=self.scale)
        if pre:
            indptr, indices, lastlen = page_table_arrays(
                [r.seq.block_ids() for r in pre], [r.start + len(r.tokens) for r in pre], bs)
            qo = torch.tensor([0] + [len(r.tokens) for r in pre], dtype=torch.int32).cumsum(0, dtype=torch.int32)
            # causal with q shorter than kv: FlashInfer aligns the mask bottom-right, so the
            # chunk's first token sees all cached positions before it (chunked prefill).
            self.prefill_wrapper.plan(qo, indptr, indices, lastlen, Hq, Hkv, D, bs, causal=True,
                                      q_data_type=self.dtype, kv_data_type=self.cache.kv_dtype, sm_scale=self.scale)
        batch = BatchAttention(self.cache, slot_mapping, num_decode,
                               self.decode_wrapper if dec else None, self.prefill_wrapper if pre else None)
        logits = self.model(input_ids, positions, batch=batch, logits_indices=logits_idx)
        return self._reorder(logits, order, R, all_logits)

    def _reorder(self, logits, order, R, all_logits):
        # Rows are in `order`; put them back in the caller's order.
        if all_logits or order == list(range(R)):
            return logits
        inverse = torch.empty(R, dtype=torch.long)
        inverse[torch.tensor(order)] = torch.arange(R)
        return logits.index_select(0, inverse.to(self.device, non_blocking=True))
