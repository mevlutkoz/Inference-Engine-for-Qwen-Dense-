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

from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks, page_table_arrays
from qengine.model.layers.attention import _fi

WORKSPACE_BYTES = 128 << 20  # per wrapper; FlashInfer's recommended split-KV scratch size


@dataclass
class StepRequest:
    seq: SequenceBlocks   # the request's block table; must cover positions start .. start+len(tokens)-1
    tokens: list[int]     # the NEW tokens of this step: a prompt chunk, or the one last sampled token
    start: int            # position of tokens[0] = number of positions already in the cache


class BatchAttention:
    """What the attention layers need for one step (vLLM calls this "attention metadata").
    Built by the runner once per step, shared by all 28 layers."""

    def __init__(self, cache: PagedKVCache, slot_mapping: torch.Tensor, num_decode: int,
                 decode_wrapper, prefill_wrapper):
        self.cache = cache
        self.slot_mapping = slot_mapping      # GPU int64 [T]
        self.num_decode = num_decode          # the first num_decode tokens are decode queries
        self.decode_wrapper = decode_wrapper  # planned for this step, or None
        self.prefill_wrapper = prefill_wrapper

    def attend(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        kv = self.cache.paged(layer)
        nd = self.num_decode
        # Both kernels write into their own slice of one output tensor (no concatenation copy).
        if nd:
            self.decode_wrapper.run(q[:nd], kv, out=out[:nd])
        if nd < q.shape[0]:
            self.prefill_wrapper.run(q[nd:], kv, out=out[nd:])
        return out


class ModelRunner:
    def __init__(self, model, cache: PagedKVCache, max_batched_tokens: int = 2048,
                 max_model_len: int | None = None):
        self.model = model
        self.cache = cache
        self.max_batched_tokens = max_batched_tokens
        self.max_model_len = max_model_len or model.cfg.max_position_embeddings
        dev = cache.k.device
        self.device = dev
        self.dtype = cache.k.dtype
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
        self._host = torch.empty(4 * max_batched_tokens, dtype=torch.int64, pin_memory=True)
        self._dev = torch.empty(4 * max_batched_tokens, dtype=torch.int64, device=dev)
        # The copy is asynchronous: before the host buffer is overwritten for the next step, the
        # previous step's copy must have finished (else the GPU could read the NEW step's ids).
        self._copied = torch.cuda.Event()
        self._copied.record()
        cfg = model.cfg
        self._heads = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        self.scale = cfg.head_dim ** -0.5

    @torch.no_grad()
    def forward(self, reqs: list[StepRequest], all_logits: bool = False) -> torch.Tensor:
        """Logits [len(reqs), vocab] of each request's last new token, in the order of reqs.
        all_logits=True (tests): logits of EVERY new token [T, vocab], in the reordered token
        order (decodes first), for teacher-forced accuracy checks."""
        bs = self.cache.block_size
        # Decodes first (one new token), then prefills; sorted() is stable, so the original
        # order is kept inside each group.
        order = sorted(range(len(reqs)), key=lambda i: len(reqs[i].tokens) != 1)
        num_decode = sum(1 for r in reqs if len(r.tokens) == 1)
        ids, pos, slots, last = [], [], [], []
        for i in order:
            r = reqs[i]
            n = len(r.tokens)
            if r.start + n > self.max_model_len:
                raise ValueError(f"request reaches {r.start + n} positions, max_model_len={self.max_model_len}")
            ids += r.tokens
            pos += range(r.start, r.start + n)
            slots += r.seq.slot_mapping(r.start, r.start + n)  # raises if blocks are missing
            last.append(len(ids) - 1)
        T, R = len(ids), len(reqs)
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
        if dec:
            indptr, indices, lastlen = page_table_arrays(
                [r.seq.block_ids() for r in dec], [r.start + 1 for r in dec], bs)
            self.decode_wrapper.plan(indptr, indices, lastlen, Hq, Hkv, D, bs,
                                     q_data_type=self.dtype, sm_scale=self.scale)
        if pre:
            indptr, indices, lastlen = page_table_arrays(
                [r.seq.block_ids() for r in pre], [r.start + len(r.tokens) for r in pre], bs)
            qo = torch.tensor([0] + [len(r.tokens) for r in pre], dtype=torch.int32).cumsum(0, dtype=torch.int32)
            # causal with q shorter than kv: FlashInfer aligns the mask bottom-right, so the
            # chunk's first token sees all cached positions before it (chunked prefill).
            self.prefill_wrapper.plan(qo, indptr, indices, lastlen, Hq, Hkv, D, bs, causal=True,
                                      q_data_type=self.dtype, sm_scale=self.scale)
        batch = BatchAttention(self.cache, slot_mapping, num_decode,
                               self.decode_wrapper if dec else None, self.prefill_wrapper if pre else None)
        logits = self.model(input_ids, positions, batch=batch, logits_indices=logits_idx)
        # Rows are in `order`; put them back in the caller's order.
        if all_logits or order == list(range(R)):
            return logits
        inverse = torch.empty(R, dtype=torch.long)
        inverse[torch.tensor(order)] = torch.arange(R)
        return logits.index_select(0, inverse.to(self.device, non_blocking=True))
