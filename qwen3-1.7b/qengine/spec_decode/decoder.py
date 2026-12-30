"""The speculative step: propose, verify in one target pass, accept (phase 7).

A decode-only step of R requests becomes:

    request r: last token t0 at position s, proposals d1..dk
    verify rows   [t0 @ s, d1 @ s+1, ..., dk @ s+k]  for every request, side by side
                  = single-token rows of ONE decode-graph replay (each row reads the request's
                    block table up to its own position; every row's K/V is written before
                    attention reads, so row j sees rows < j: a causal pass over k+1 tokens)
    logits row j  = the target's distribution of the token after row j's token
    accept        greedy: the longest prefix with d_j == argmax(row j-1), then argmax of the
                  first mismatching row (or the bonus row k); sampling: rejection_sample()
    KV cache      rejected rows' slots hold garbage K/V beyond num_computed; nothing reads
                  them, and the next step overwrites them (the blocks stay with the request)

Steps with a prefill chunk run the normal (non-speculative) path; proposers watch them to keep
their draft state current.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from qengine.cache.paged_kv_cache import PagedKVCache, bytes_per_block
from qengine.engine.model_runner import StepRequest
from qengine.spec_decode.proposers import GRAPH_ROWS, DraftProposer, Eagle3Proposer, NgramProposer
from qengine.spec_decode.rejection import rejection_sample, target_probs

METHODS = ("ngram", "draft", "eagle3")


@dataclass
class SpecConfig:
    method: str                      # "ngram" | "draft" | "eagle3"
    num_speculative_tokens: int = 4  # k: proposals per step
    ngram_max: int = 4
    ngram_min: int = 2
    draft_dir: str | None = None     # "draft": a smaller model of the same family; "eagle3": the head

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"unknown speculative method {self.method!r}, expected one of {METHODS}")
        if not 1 <= self.num_speculative_tokens < GRAPH_ROWS:
            raise ValueError("num_speculative_tokens must be in 1..63")
        if self.method != "ngram" and not self.draft_dir:
            raise ValueError(f"method {self.method!r} needs draft_dir")


def unsupported(params) -> list[str]:
    """Sampling features the speculative step does not implement (vLLM refused the same ones
    for a long time): they need per-token state the verifier would have to replay."""
    bad = []
    if params.repetition_penalty != 1.0 or params.frequency_penalty or params.presence_penalty:
        bad.append("penalties")
    if params.min_tokens:
        bad.append("min_tokens")
    if params.logprobs is not None:
        bad.append("logprobs")
    if params.keep_logits:
        bad.append("keep_logits")
    if params.structured:
        bad.append("structured output")
    return bad


class SpeculativeDecoder:
    def __init__(self, cfg: SpecConfig, target, max_batched_tokens: int):
        self.cfg = cfg
        self.target = target
        self.max_batched_tokens = max_batched_tokens
        self.draft = None
        dtype = target.model.embed_tokens.weight.dtype
        if cfg.method == "draft":
            from qengine.model.qwen3 import build_model

            self.draft, _ = build_model(cfg.draft_dir, next(target.parameters()).device, dtype, engine=target.engine)
            if self.draft.cfg.vocab_size != target.cfg.vocab_size:
                raise ValueError("the draft model has another vocabulary")
        elif cfg.method == "eagle3":
            from qengine.spec_decode.eagle3 import default_aux_layers, load_eagle3

            target.model.enable_aux(default_aux_layers(target.cfg.num_hidden_layers),
                                    max(max_batched_tokens, GRAPH_ROWS))
            self.draft = load_eagle3(cfg.draft_dir, target, max(max_batched_tokens, GRAPH_ROWS))
        self.proposer = NgramProposer(cfg.ngram_max, cfg.ngram_min) if cfg.method == "ngram" else None
        self.stats = {"steps": 0, "drafted": 0, "accepted": 0, "emitted": 0}

    @property
    def draft_block_bytes(self) -> int:
        if self.draft is None:
            return 0
        return bytes_per_block(self.draft.cfg, self.draft.model.embed_tokens.weight.dtype)

    def attach(self, num_blocks: int, max_model_len: int, cuda_graph: bool) -> None:
        """Create the draft's KV cache (same block ids as the target's) and its runner."""
        if self.draft is None:
            return
        dev = next(self.target.parameters()).device
        dtype = self.target.model.embed_tokens.weight.dtype
        cache = PagedKVCache(self.draft.cfg, num_blocks, dev, dtype)
        cls = DraftProposer if self.cfg.method == "draft" else Eagle3Proposer
        self.proposer = cls(self.draft, cache, self.max_batched_tokens, max_model_len)
        if cuda_graph:
            self.proposer.runner.capture_all(GRAPH_ROWS)

    def after_normal_step(self, scheduled, starts, offsets) -> None:
        aux = self.target.model.aux_buf if self.proposer.needs_aux else None
        self.proposer.after_normal_step(scheduled, starts, offsets, aux)

    # ------------------------------------------------------------------ the speculative step

    def _choose_k(self, eng, reqs) -> list[int]:
        pool = eng.scheduler.pool
        rows_left = GRAPH_ROWS - len(reqs)
        ks = []
        for r in reqs:
            k = min(self.cfg.num_speculative_tokens,
                    r.params.max_new_tokens - len(r.output_ids) - 1,   # never emit past max_new_tokens
                    eng.runner.max_model_len - r.num_tokens,            # rows stay inside max_model_len
                    rows_left)
            k = max(k, 0)
            # Room for the verify rows: positions num_computed .. num_computed + k. Speculation
            # never preempts anyone: with too few free blocks it just guesses fewer tokens.
            while k > 0 and r.seq.blocks_needed(r.num_computed + 1 + k) > pool.num_free:
                k -= 1
            if k:
                r.seq.grow(pool, r.num_computed + 1 + k)
            rows_left -= k
            ks.append(k)
        return ks

    def _accept(self, logits, reqs, drafts, offs) -> list[list[int]]:
        """Tokens each request emits this step: accepted drafts + one target token."""
        out: list[list[int] | None] = [None] * len(reqs)
        greedy = [i for i, r in enumerate(reqs) if r.params.temperature == 0]
        if greedy:
            am = logits.argmax(-1).tolist()  # the step's one sync for greedy rows
            for i in greedy:
                d, o, m = drafts[i], offs[i], 0
                while m < len(d) and am[o + m] == d[m]:
                    m += 1
                out[i] = d[:m] + [am[o + m]]
        samp = [i for i, r in enumerate(reqs) if r.params.temperature != 0]
        if samp:
            dev = logits.device
            K = max(len(drafts[i]) for i in samp)
            # Row index of (request, j); j past the request's own drafts repeats its last row
            # (num_draft keeps those out of the result).
            idx = torch.tensor([[offs[i] + min(j, len(drafts[i])) for j in range(K + 1)] for i in samp], device=dev)
            ps = [reqs[i].params for i in samp]
            rep = lambda v, dt: torch.tensor(v, dtype=dt, device=dev).repeat_interleave(K + 1)  # noqa: E731
            p = target_probs(logits[idx.view(-1)],
                             rep([q.temperature for q in ps], torch.float32), rep([q.top_k for q in ps], torch.long),
                             rep([q.top_p for q in ps], torch.float32), rep([q.min_p for q in ps], torch.float32),
                             filters=any(q.top_k or q.top_p < 1.0 or q.min_p for q in ps)).view(len(samp), K + 1, -1)
            draft = torch.tensor([drafts[i] + [0] * (K - len(drafts[i])) for i in samp], dtype=torch.long, device=dev)
            nd = torch.tensor([len(drafts[i]) for i in samp], device=dev)
            no_greedy = torch.zeros(len(samp), dtype=torch.bool, device=dev)
            # Seeded requests draw from their own generator, so their output does not depend on
            # what else is in the batch; the rest share the global one.
            seeded = [j for j, i in enumerate(samp) if reqs[i].params.seed is not None]
            plain = [j for j in range(len(samp)) if reqs[samp[j]].params.seed is None]
            res: dict[int, tuple[int, int]] = {}
            if plain:
                sel = torch.tensor(plain, device=dev)
                acc, nxt = rejection_sample(p[sel], draft[sel], None, nd[sel], no_greedy[sel])
                res.update(zip(plain, zip(acc.tolist(), nxt.tolist())))
            for j in seeded:
                r = reqs[samp[j]]
                if getattr(r, "spec_gen", None) is None:
                    r.spec_gen = torch.Generator(device=dev).manual_seed(r.params.seed)
                acc, nxt = rejection_sample(p[j:j + 1], draft[j:j + 1], None, nd[j:j + 1], no_greedy[:1], r.spec_gen)
                res[j] = (acc.item(), nxt.item())
            for j, i in enumerate(samp):
                m, t = res[j]
                out[i] = drafts[i][:m] + [t]
        return out

    @torch.no_grad()
    def step(self, eng, out):
        reqs = [r for r, _ in out.scheduled]
        ks = self._choose_k(eng, reqs)
        drafts = [d[:k] for d, k in zip(self.proposer.propose(reqs, ks), ks)]
        steps, offs = [], []
        for r, d in zip(reqs, drafts):
            offs.append(len(steps))
            for j, t in enumerate([r.token_ids[-1]] + d):
                steps.append(StepRequest(r.seq, [t], r.num_computed + j))
        logits = eng.runner.forward(steps)
        aux = None
        if self.proposer.needs_aux:   # rows are single tokens in caller order (graph or eager)
            aux = self.target.model.aux_buf[:len(steps)].clone()
        emitted = self._accept(logits, reqs, drafts, offs)

        finished, eng.last_emitted = [], []
        for i, r in enumerate(reqs):
            toks, nc0 = emitted[i], r.num_computed
            reason, n = None, 0
            for t in toks:
                n += 1
                reason = eng.scheduler.append_token(r, t)
                if eng.detokenize:
                    stop = r.detok.update(t, stop_terminated=reason in ("eos", "stop"))
                    if stop is not None:   # a stop string: it wins over the other reasons
                        r.stop_reason, reason = stop, "stop"
                if reason is not None:
                    break  # tokens after a finish are dropped
            # Positions nc0 .. nc0+n-1 (t0 and the accepted drafts) now have valid K/V.
            r.num_computed = nc0 + n
            eng.scheduler.register_full_blocks(r)
            self.stats["drafted"] += len(drafts[i])
            self.stats["accepted"] += len(toks) - 1
            self.stats["emitted"] += n
            if reason is None:
                if aux is not None:
                    self.proposer.after_verify(r, nc0, len(toks) - 1, aux[offs[i]:offs[i] + len(toks)])
            else:
                eng.scheduler.finish(r, reason)
                finished.append(r)
            eng.last_emitted.append((r, toks[:n]))
        self.stats["steps"] += 1
        eng.last_step_tokens = [1 + len(d) for d in drafts]
        eng.last_sampled = [(r, t[-1]) for r, t in eng.last_emitted]
        return finished
