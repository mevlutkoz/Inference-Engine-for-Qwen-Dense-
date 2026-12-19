"""The batched sampler: logits of the rows that produce a token this step -> one token per row.

Pipeline (vLLM V1 order; later sub-steps add their stages where marked):

    logits [R, V] (model dtype)
      -> penalties          repetition / frequency / presence, min_tokens   (fp32 copy;
                            qengine/kernels/penalties.py; greedy rows are penalized too)
      -> temperature        x / T
      -> min-p              drop p < min_p * max(p)
      -> top-k              keep the k most likely
      -> top-p              keep the smallest most-likely set with mass >= top_p
      -> draw one token
    greedy rows (T == 0) take argmax(logits); an all-greedy batch never leaves argmax.

Two ways to run the filters and the draw, chosen per batch:

  top-k path   every sampling row has 1 <= top_k <= TOPK_PATH_MAX (Qwen3's recommended
               settings always do: k = 20). One torch.topk pass over the full row picks the
               k_max candidates; temperature, min-p, top-p and the draw then run on a
               [R, k_max] tensor. Exact, not an approximation:
                 * min-p compares p_i / p_max = exp((x_i - x_max) / T): no normalization
                   needed, and the max is always among the candidates;
                 * top-p is applied after top-k (top-k first, as in vLLM and FlashInfer),
                   i.e. on the k survivors, renormalized.

  full path    otherwise (no top-k, or k > TOPK_PATH_MAX): one Triton kernel turns the
               rows into fp32 probabilities with temperature and the min-p cut
               (qengine/kernels/softmax.py), then FlashInfer samples from them:
                 * with top-k / top-p: its sort-free kernels. They draw a candidate by inverse
                   CDF over the unsorted row, check it against a pivot with one parallel
                   reduction ("is the mass of more likely tokens already >= top_p?"), and
                   redraw above the pivot if it fails. A few reductions replace a full sort of
                   151,936 values;
                 * otherwise: plain inverse-CDF sampling (see _sample_full on why not
                   noise-based draws).

  seeded rows  rows with SamplingParams.seed: thresholds in logit space and a race whose noise
               is keyed by (seed, output index), in our Triton kernel
               (qengine/kernels/seeded_sampling.py). The same seed gives the same tokens in any
               batch and after preemption. Top-k ties are kept there (HF semantics), so the kept
               set depends on values only.
"""

from __future__ import annotations

import qengine.cuda_env  # noqa: F401  (explicit: CUDA_HOME before flashinfer)
import flashinfer.sampling as fis
import torch

from qengine.kernels.penalties import apply_penalties
from qengine.kernels.seeded_sampling import philox_key, seeded_sample
from qengine.kernels.softmax import temperature_softmax
from qengine.sampling.params import SamplingParams

# Largest top_k served by the top-k path. torch.topk's cost hardly depends on k (radix select:
# 212-231 µs at R = 64 for k = 20..1024, measured); the [R, k] work after it is small.
TOPK_PATH_MAX = 1024


class Sampler:
    def __init__(self, vocab_size: int, device: torch.device | str, max_rows: int = 64):
        self.vocab_size = vocab_size
        self.device = torch.device(device)
        self.generator: torch.Generator | None = None  # None = torch's default CUDA generator
        self._alloc(max_rows)
        # Penalty state, one slot per request that uses penalties (allocated on first use):
        #   counts[slot, t]      how many times token t was generated (int32)
        #   prompt_seen[slot, t] token t occurs in the prompt (repetition penalty only)
        # Built once from the request's tokens, then +1 on the GPU for every sampled token. A
        # preemption drops only K/V, never tokens, so the counts stay valid; release() frees the
        # slot when the request finishes. Doubles when full (8, 16, ... slots x 0.76 MB).
        self.counts: torch.Tensor | None = None
        self.prompt_seen: torch.Tensor | None = None
        self._slot_of: dict[str, int] = {}
        self._free_slots: list[int] = []

    def _alloc(self, rows: int):
        # Pinned host staging buffers, written by the CPU each step and copied with
        # non_blocking=True: no per-step cudaHostAlloc, and the copy overlaps with the CPU work
        # that follows. Reuse is safe: every step ends with a sync (the host reads the tokens)
        # before the next step writes these buffers again.
        self._f32 = torch.empty(4, rows, dtype=torch.float32, pin_memory=True)  # T, top_p, min_p, greedy
        self._i32 = torch.empty(rows, dtype=torch.int32, pin_memory=True)        # top_k
        # Seeded rows have their own staging buffers: the unseeded path's non_blocking copies
        # may still be queued when these are written in the same call.
        self._s_f32 = torch.empty(3, rows, dtype=torch.float32, pin_memory=True)  # T, top_p, min_p
        self._s_i64 = torch.empty(3, rows, dtype=torch.int64, pin_memory=True)    # row, key, top_k
        self.max_rows = rows

    @torch.no_grad()
    def __call__(self, logits: torch.Tensor, params: list[SamplingParams], steps: list[int] | None = None,
                 requests: list | None = None, bitmask: tuple[torch.Tensor, list[int]] | None = None
                 ) -> torch.Tensor:
        """logits: [R, V] on the GPU, params: R SamplingParams.
        steps: R output indices (tokens generated so far); needed for seeds and min_tokens.
        requests: R objects with request_id, prompt_len, token_ids and eos_token_ids; needed for
        penalties and min_tokens. bitmask: (int32 [R, W] on the GPU, rows) from structured
        output; tokens whose bit is 0 are impossible in those rows. Returns int64 tokens [R]
        (GPU). The caller's logits are never modified."""
        pen = [i for i, p in enumerate(params) if p.has_penalties]
        if pen or bitmask is not None or any(p.min_tokens > 0 for p in params):
            logits = self.penalized_logits(logits, params, steps, requests, bitmask)
        tokens = self._draw(logits, params, steps)
        if pen:
            # The sampled tokens join the counts on the GPU: no host round trip.
            rows = torch.tensor(pen, pin_memory=True).to(self.device, non_blocking=True)
            slots = torch.tensor([self._slot_of[requests[i].request_id] for i in pen],
                                 pin_memory=True).to(self.device, non_blocking=True)
            self.counts.index_put_((slots, tokens.index_select(0, rows)),
                                   torch.ones(len(pen), dtype=torch.int32, device=self.device), accumulate=True)
        return tokens

    def penalized_logits(self, logits: torch.Tensor, params: list[SamplingParams], steps: list[int] | None,
                         requests: list | None, bitmask=None) -> torch.Tensor:
        """fp32 copy of the logits with the grammar mask, penalties and min_tokens applied
        (before temperature)."""
        needs = any(p.has_penalties or p.min_tokens > 0 for p in params)
        if needs and (steps is None or requests is None):
            raise ValueError("penalties and min_tokens need steps and requests")
        x = logits.to(torch.float32, copy=True)
        if bitmask is not None:
            from qengine.sampling.structured import apply_bitmask  # lazy: importing xgrammar takes ~4 s
            apply_bitmask(x, bitmask[0], bitmask[1])  # -inf stays -inf through the penalties
        pen = [i for i, p in enumerate(params) if p.has_penalties]
        if pen:
            slots = [self._slot(requests[i]) for i in pen]
            # 1 / rep in double, then fp32: exactly what HF's x / rep does (see the kernel).
            f = torch.tensor([[params[i].repetition_penalty for i in pen],
                              [1.0 / params[i].repetition_penalty for i in pen],
                              [params[i].frequency_penalty for i in pen], [params[i].presence_penalty for i in pen]],
                             dtype=torch.float32, pin_memory=True)
            ix = torch.tensor([pen, slots], dtype=torch.int64, pin_memory=True)
            f, ix = f.to(self.device, non_blocking=True), ix.to(self.device, non_blocking=True)
            apply_penalties(x, ix[0], ix[1], self.counts, self.prompt_seen, f[0], f[1], f[2], f[3])
        # min_tokens: stop tokens are impossible until enough tokens exist: EOS (unless
        # ignore_eos) and the request's stop_token_ids.
        r_idx, t_idx = [], []
        for i, p in enumerate(params):
            if p.min_tokens and steps[i] < p.min_tokens:
                stops = set(p.stop_token_ids) if p.ignore_eos else set(requests[i].eos_token_ids) | set(p.stop_token_ids)
                for t in sorted(stops):
                    r_idx.append(i)
                    t_idx.append(t)
        if r_idx:
            ix = torch.tensor([r_idx, t_idx], dtype=torch.int64, pin_memory=True).to(self.device, non_blocking=True)
            x.index_put_((ix[0], ix[1]), torch.tensor(float("-inf"), device=self.device))
        return x

    def _slot(self, req) -> int:
        s = self._slot_of.get(req.request_id)
        if s is not None:
            return s
        if not self._free_slots:
            self._grow_slots()
        s = self._free_slots.pop()
        self._slot_of[req.request_id] = s
        self.counts[s].zero_()
        self.prompt_seen[s].zero_()
        prompt = torch.tensor(req.token_ids[:req.prompt_len], pin_memory=True).to(self.device, non_blocking=True)
        self.prompt_seen[s, prompt] = True
        out = req.token_ids[req.prompt_len:]
        if out:  # a request whose penalties start late (or a rebuilt state) counts what it has
            ids = torch.tensor(out, pin_memory=True).to(self.device, non_blocking=True)
            self.counts[s].index_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
        return s

    def _grow_slots(self):
        old = 0 if self.counts is None else self.counts.shape[0]
        new = max(8, 2 * old)
        counts = torch.zeros(new, self.vocab_size, dtype=torch.int32, device=self.device)
        seen = torch.zeros(new, self.vocab_size, dtype=torch.bool, device=self.device)
        if old:
            counts[:old] = self.counts
            seen[:old] = self.prompt_seen
        self.counts, self.prompt_seen = counts, seen
        self._free_slots.extend(range(new - 1, old - 1, -1))

    def release(self, request_id: str) -> None:
        """The request finished: its penalty slot (if any) becomes free."""
        s = self._slot_of.pop(request_id, None)
        if s is not None:
            self._free_slots.append(s)

    @property
    def num_slots_in_use(self) -> int:
        return len(self._slot_of)

    def _draw(self, logits: torch.Tensor, params: list[SamplingParams], steps: list[int] | None) -> torch.Tensor:
        R = logits.shape[0]
        assert len(params) == R
        if all(p.greedy for p in params):
            return logits.argmax(dim=-1)  # phases 1-3 path, unchanged
        if R > self.max_rows:
            self._alloc(max(R, 2 * self.max_rows))
        seeded = [i for i, p in enumerate(params) if not p.greedy and p.seed is not None]
        if not seeded:
            return self._sample_unseeded(logits, params)
        if steps is None or len(steps) != R:
            raise ValueError("seeded sampling needs the output index of every row (steps)")
        # Rows without a seed (and greedy rows) take the shared path; the seeded rows' draws from
        # it are replaced. Splitting the batch would cost more launches than it saves.
        if any(not p.greedy and p.seed is None for p in params):
            tokens = self._sample_unseeded(logits, params)
        else:
            tokens = logits.argmax(dim=-1)
        seeded_tokens, rows = self._sample_seeded(logits, [params[i] for i in seeded], [steps[i] for i in seeded],
                                                  seeded)
        tokens[rows] = seeded_tokens
        return tokens

    def _sample_seeded(self, logits, ps: list[SamplingParams], steps: list[int], rows: list[int]):
        """The rows with a seed: thresholds in logit space, then the keyed race
        (qengine/kernels/seeded_sampling.py). Every op here works row by row with exact or
        elementwise arithmetic, so a row's token does not depend on the other rows."""
        S, V = len(ps), self.vocab_size
        f32, i64 = self._s_f32[:, :S], self._s_i64[:, :S]
        for j, (p, step, row) in enumerate(zip(ps, steps, rows)):
            f32[0, j], f32[1, j], f32[2, j] = p.temperature, p.top_p, p.min_p
            i64[0, j], i64[1, j], i64[2, j] = row, philox_key(p.seed, step), p.top_k
        df, di = f32.to(self.device, non_blocking=True), i64.to(self.device, non_blocking=True)
        temperature, top_p, min_p = df[0], df[1], df[2]
        keys, top_k = di[1], di[2]
        x = logits.index_select(0, di[0])  # [S, V], contiguous rows

        any_top_p = any(p.top_p < 1.0 for p in ps)
        if all(0 < p.top_k <= TOPK_PATH_MAX for p in ps) and max(p.top_k for p in ps) < V:
            cand = torch.topk(x, max(p.top_k for p in ps), dim=-1, sorted=True).values
        elif any_top_p or any(0 < p.top_k < V for p in ps):
            cand = torch.sort(x, dim=-1, descending=True).values  # values only: exact
        else:
            cand = None
        if cand is not None:
            x0 = cand[:, 0].float().contiguous()  # a column view otherwise (stride C)
            C = cand.shape[1]
            valid = (top_k >= 1) & (top_k <= C)
            kth = cand.gather(1, (top_k.clamp(1, C) - 1).unsqueeze(1)).squeeze(1).float()
            thr = torch.where(valid, kth, float("-inf"))
        else:
            x0 = x.amax(dim=-1).float()
            thr = torch.full_like(x0, float("-inf"))
        # min-p: p_i / p_max >= min_p  <=>  x_i >= x_max + T ln(min_p); min_p = 0 gives -inf.
        thr = torch.maximum(thr, x0 + temperature * torch.log(min_p))
        return seeded_sample(x, cand if any_top_p else None, x0, temperature, thr, top_p, keys), di[0]

    def _sample_unseeded(self, logits: torch.Tensor, params: list[SamplingParams]) -> torch.Tensor:
        R = logits.shape[0]
        V = self.vocab_size
        sampling = [p for p in params if not p.greedy]
        k_max = max(p.top_k for p in sampling)
        topk_path = all(0 < p.top_k <= TOPK_PATH_MAX for p in sampling) and k_max < V

        f32, i32 = self._f32[:, :R], self._i32[:R]
        for i, p in enumerate(params):
            # A greedy row goes through the sampling kernels with the others (one launch for
            # the batch is cheaper than splitting it); its draw is replaced by argmax below.
            # T = 1 keeps its numbers finite; on the top-k path it gets all k_max candidates.
            f32[0, i] = p.temperature if not p.greedy else 1.0
            f32[1, i] = p.top_p
            f32[2, i] = p.min_p
            f32[3, i] = 1.0 if p.greedy else 0.0
            if topk_path:
                i32[i] = p.top_k if not p.greedy else k_max
            else:
                i32[i] = p.top_k if 0 < p.top_k < V else V
        dev_f32 = f32.to(self.device, non_blocking=True)
        top_k = i32.to(self.device, non_blocking=True)
        temperature, top_p, min_p, greedy = dev_f32[0], dev_f32[1], dev_f32[2], dev_f32[3] > 0.0
        any_min_p = any(p.min_p > 0.0 for p in sampling)
        any_top_p = any(p.top_p < 1.0 for p in sampling)

        if topk_path:
            tokens = self._sample_top_k(logits, k_max, temperature, top_k, top_p, min_p, any_min_p, any_top_p)
        else:
            any_top_k = any(0 < p.top_k < V for p in sampling)
            tokens = self._sample_full(logits, temperature, top_k, top_p, min_p, any_top_k, any_top_p)
        if len(sampling) < R:
            tokens = torch.where(greedy, logits.argmax(dim=-1), tokens)
        return tokens

    def _sample_top_k(self, logits, k_max, temperature, top_k, top_p, min_p, any_min_p, any_top_p):
        # sorted=True: column 0 is the max (min-p needs it) and the cumulative sum for top-p
        # runs from the most likely candidate down. Ties at the k-th place are broken by topk.
        vals, idx = torch.topk(logits, k_max, dim=-1, sorted=True)
        x = vals.float().div_(temperature.unsqueeze(1))  # fp32, as on the full path
        cols = torch.arange(k_max, device=x.device)
        x.masked_fill_(cols >= top_k.unsqueeze(1), float("-inf"))  # rows whose k < k_max
        probs = torch.softmax(x, dim=-1)
        if any_min_p:
            probs.masked_fill_(probs < min_p.unsqueeze(1) * probs[:, :1], 0.0)
            probs.div_(probs.sum(dim=-1, keepdim=True))
        if any_top_p:
            before = probs.cumsum(dim=-1) - probs  # mass of the strictly more likely candidates
            probs.masked_fill_(before >= top_p.unsqueeze(1), 0.0)
            probs.div_(probs.sum(dim=-1, keepdim=True))
        local = fis.sampling_from_probs(probs, generator=self.generator).long()
        return idx.gather(1, local.unsqueeze(1)).squeeze(1)

    def _sample_full(self, logits, temperature, top_k, top_p, min_p, any_top_k, any_top_p):
        # One kernel: logits (bf16, or the fp32 penalized copy) -> x / T -> softmax -> min-p
        # cut, renormalized fp32 probabilities (qengine/kernels/softmax.py). It replaces an fp32
        # copy, a division and torch.softmax (three full [R, V] passes; 820 -> ~300 µs kernel
        # time at R = 64 for temperature-only sampling, measured). fp32, because bf16 has 8 bits
        # of mantissa: x / T and the softmax would lose the differences between close logits.
        probs = temperature_softmax(logits, temperature, min_p)
        # Then inverse-CDF sampling over the probabilities, not a noise-based draw
        # (FlashInfer's sampling_from_logits, or argmax(p / Exp(1)) with torch's exponential_ as
        # vLLM's random_sample does): fp32 noise is built from a 24-bit uniform, so its smallest
        # Exp(1) value is 2^-24 = 6e-8 (measured over 1e8 draws). A token with p < ~6e-8 x p_max
        # then almost never wins, and a 150k-token tail of such tokens loses most of its mass
        # (tests/test_sampler.py, temperature_0.7: 148 expected tail draws, 36-42 drawn by
        # sampling_from_logits).
        if any_top_k:
            # Sort-free: draw by inverse CDF, check the draw against a pivot with one parallel
            # reduction, redraw above the pivot if it fails (top_p 0.999 keeps a 150k-token
            # tail: test case "top_p_0.999").
            tokens = fis.top_k_top_p_sampling_from_probs(probs, top_k, top_p, generator=self.generator)
        elif any_top_p:
            # The same rejection scheme without the top-k part: the fused top-k/top-p call ran a
            # radix top-k mask even for k = V (257 µs at R = 64, measured).
            tokens = fis.top_p_sampling_from_probs(probs, top_p, generator=self.generator)
        else:
            tokens = fis.sampling_from_probs(probs, generator=self.generator)
        return tokens.long()  # FlashInfer returns int32; argmax and the engine use int64
