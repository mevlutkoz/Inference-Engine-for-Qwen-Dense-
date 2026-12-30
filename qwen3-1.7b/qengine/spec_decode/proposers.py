"""Proposers: who guesses the next k tokens.

    NgramProposer   copies what followed the latest earlier occurrence of the context's last
                    n tokens (prompt lookup decoding). No model, CPU only.
    DraftProposer   a small model of the same family (Qwen3-0.6B) runs k greedy decode steps.
    Eagle3Proposer  a one-layer head fed with the target's hidden states runs k greedy steps.

All proposals are greedy (deterministic), so the verifier treats them as one-hot proposals:
the rejection sampler is still exact (rejection.py).

The two model proposers keep their own paged KV cache but share the TARGET's block tables: a
request's block b holds the target's K/V of its positions in target_cache[b] and the draft's in
draft_cache[b]. No second allocator, no second prefix cache; blocks are allocated, shared and
freed by the target scheduler and the draft follows.

Draft state per request (attributes set on the Request):
    spec_dc     positions whose draft K/V is valid ("draft computed")
    spec_epoch  num_preemptions when spec_dc was set: a preempted request lost its blocks, so
                its draft state starts over
    spec_aux    (EAGLE) target hidden-state rows of positions spec_dc .. num_computed-1, not yet
                fed to the head

Catching up: before proposing, the draft must have processed every position up to the newest
one. Most of the time that is 1 to k+1 positions (what the last verification accepted); they
run as single-token rows of ONE graph replay (rows of a request at consecutive positions see
each other: every row's K/V is written before attention reads). Long catch-ups (a prompt just
prefilled) run eagerly, as one multi-token row per request, as soon as they pile up.
"""

from __future__ import annotations

import numpy as np
import torch

from qengine.engine.model_runner import ModelRunner, StepRequest

GRAPH_ROWS = 64        # largest captured decode graph: rows per replay
CATCHUP_EAGER = 32     # pending positions above which a catch-up runs eagerly after a normal step


class NgramProposer:
    """Prompt lookup decoding (Saxena 2023; vLLM's "ngram" method): find the most recent earlier
    occurrence of the last n tokens (n = max..min) and propose the tokens that followed it."""

    needs_aux = False

    def __init__(self, n_max: int = 4, n_min: int = 2):
        if not 1 <= n_min <= n_max:
            raise ValueError("need 1 <= ngram_min <= ngram_max")
        self.n_max, self.n_min = n_max, n_min

    def after_normal_step(self, *args) -> None:
        pass

    def after_verify(self, *args) -> None:
        pass

    def propose_one(self, tokens: list[int], k: int) -> list[int]:
        if k <= 0:
            return []
        arr = np.asarray(tokens, dtype=np.int64)
        L = len(arr)
        for n in range(self.n_max, self.n_min - 1, -1):
            if L <= n:
                continue
            suffix = arr[L - n:]
            # windows starting at 0 .. L-n-1: every earlier occurrence (not the suffix itself)
            win = np.lib.stride_tricks.sliding_window_view(arr[:L - 1], n)
            hits = np.flatnonzero((win == suffix).all(axis=1))
            if hits.size:
                start = int(hits[-1]) + n          # most recent occurrence: the freshest context
                return arr[start:start + k].tolist()
        return []

    def propose(self, reqs, ks) -> list[list[int]]:
        return [self.propose_one(r.token_ids, k) for r, k in zip(reqs, ks)]


class _ModelProposer:
    """Shared machinery of the draft-model and EAGLE proposers."""

    needs_aux = False

    def __init__(self, draft, cache, max_batched_tokens: int, max_model_len: int):
        self.draft = draft
        self.cache = cache
        self.runner = ModelRunner(draft, cache, max_batched_tokens, max_model_len)
        self.max_batched_tokens = max_batched_tokens

    # Subclasses define: _end(req) = first position not to catch up to; _token(req, p) = the
    # token row p reads; _fill_hidden(rows) for EAGLE; _to_target(ids) for the draft vocabulary.
    def _token(self, req, p: int) -> int:
        raise NotImplementedError

    def _end(self, req) -> int:
        raise NotImplementedError

    def _fill_hidden(self, rows: list[tuple]) -> None:
        pass

    def _consume(self, req, n: int) -> None:
        req.spec_dc += n

    def _sync(self, req, start: int) -> None:
        """(Re)start the draft state of a request whose target state begins at `start`."""
        if getattr(req, "spec_epoch", None) != req.num_preemptions or getattr(req, "spec_dc", None) is None:
            req.spec_epoch = req.num_preemptions
            req.spec_dc = start
            req.spec_aux = []

    def _eager_catchup(self, items: list[tuple]) -> None:
        """items: (req, end). Runs positions spec_dc .. end-1 of each request, K/V writes only,
        in pieces that fit the token budget."""
        pending = [(req, end) for req, end in items if end > req.spec_dc]
        while pending:
            chunk, used, rest = [], 0, []
            for req, end in pending:
                n = min(end - req.spec_dc, self.max_batched_tokens - used)
                if n <= 0:
                    rest.append((req, end))
                    continue
                chunk.append((req, req.spec_dc + n))
                used += n
                if req.spec_dc + n < end:
                    rest.append((req, end))
            self._run_eager(chunk)
            pending = rest

    def _run_eager(self, chunk):
        # Requests with one row go first: the runner puts single-token rows first (decode
        # kernel), so the flat token order is exactly this order (hidden_in must match it).
        chunk = sorted(chunk, key=lambda it: it[1] - it[0].spec_dc != 1)
        rows = [(req, p) for req, end in chunk for p in range(req.spec_dc, end)]
        self._fill_hidden(rows)
        steps = [StepRequest(req.seq, [self._token(req, p) for p in range(req.spec_dc, end)], req.spec_dc)
                 for req, end in chunk]
        self.runner.forward(steps)
        for req, end in chunk:
            self._consume(req, end - req.spec_dc)

    def after_normal_step(self, scheduled, starts, offsets, aux=None) -> None:
        for (req, n), s in zip(scheduled, starts):
            if req.finish_reason is not None:
                continue
            self._sync(req, s)
        # Leave the newest position for the next proposal, and never pass num_computed: in the
        # middle of a chunked prefill the target has no blocks beyond it yet.
        lim = lambda r: min(self._end(r) - 1, r.num_computed)  # noqa: E731
        long = [(req, lim(req)) for (req, _) in scheduled
                if req.finish_reason is None and lim(req) - req.spec_dc > CATCHUP_EAGER]
        if long:
            self._eager_catchup(long)

    def propose(self, reqs, ks) -> list[list[int]]:
        drafts: list[list[int]] = [[] for _ in reqs]
        live = [i for i, k in enumerate(ks) if k > 0]
        if not live:
            return drafts
        for i in live:
            self._sync(reqs[i], reqs[i].num_computed)
        # Very long catch-ups (e.g. the first spec step after a prompt) run eagerly first.
        long = [(reqs[i], self._end(reqs[i]) - 1) for i in live if self._end(reqs[i]) - reqs[i].spec_dc > GRAPH_ROWS // 4]
        if long:
            self._eager_catchup(long)
        # Catch-up rows (the last one of each request yields its first proposal), in graph replays.
        live = [i for i in live if self._end(reqs[i]) > reqs[i].spec_dc]  # nothing to start from
        rows = [(reqs[i], p, i) for i in live for p in range(reqs[i].spec_dc, self._end(reqs[i]))]
        for c in range(0, len(rows), GRAPH_ROWS):
            part = rows[c:c + GRAPH_ROWS]
            self._fill_hidden([(r, p) for r, p, _ in part])
            logits = self.runner.forward([StepRequest(r.seq, [self._token(r, p)], p) for r, p, _ in part])
            ids = self._to_target(logits.argmax(-1))
            self._after_rows(part, ids)
            tok = ids.tolist()
            for j, (r, p, i) in enumerate(part):
                if p == self._end(r) - 1:
                    drafts[i].append(tok[j])
        pos = {i: self._end(reqs[i]) - 1 for i in live}
        for i in live:
            self._consume(reqs[i], self._end(reqs[i]) - reqs[i].spec_dc)
        # Decode steps 2..k: one row per request that still wants tokens.
        for step in range(1, max(ks)):
            act = [i for i in live if ks[i] > step]
            if not act:
                break
            self._fill_decode([(reqs[i], i) for i in act])
            logits = self.runner.forward([StepRequest(reqs[i].seq, [drafts[i][-1]], pos[i] + step) for i in act])
            ids = self._to_target(logits.argmax(-1))
            self._after_decode([i for i in act], ids)
            for i, t in zip(act, ids.tolist()):
                drafts[i].append(t)
        return drafts

    def _to_target(self, ids: torch.Tensor) -> torch.Tensor:
        return ids

    def _after_rows(self, part, ids) -> None:
        pass

    def _fill_decode(self, items) -> None:
        pass

    def _after_decode(self, act, ids) -> None:
        pass

    def after_verify(self, req, start: int, accepted: int, aux_rows) -> None:
        pass


class DraftProposer(_ModelProposer):
    """A smaller model of the same family. Row p reads token_ids[p] (plain decoding)."""

    def _token(self, req, p):
        return req.token_ids[p]

    def _end(self, req):
        return req.num_tokens


class Eagle3Proposer(_ModelProposer):
    """Row p reads token_ids[p+1] and the target's hidden state at p (through fc); the head's
    own later steps read its previous pre-norm output instead."""

    needs_aux = True

    def __init__(self, draft, cache, max_batched_tokens, max_model_len):
        super().__init__(draft, cache, max_batched_tokens, max_model_len)
        self._prev: dict[int, torch.Tensor] = {}   # request index -> pre-norm hidden of its last row

    def _token(self, req, p):
        return req.token_ids[p + 1]

    def _end(self, req):
        return req.num_computed

    def _aux_rows(self, req, a: int, b: int) -> torch.Tensor:
        """Pending target rows of positions a..b-1 (a >= spec_dc)."""
        allrows = torch.cat(req.spec_aux) if len(req.spec_aux) != 1 else req.spec_aux[0]
        req.spec_aux = [allrows]
        return allrows[a - req.spec_dc:b - req.spec_dc]

    def _fill_hidden(self, rows) -> None:
        if not rows:
            return
        parts, i = [], 0
        while i < len(rows):
            r, p = rows[i]
            j = i
            while j + 1 < len(rows) and rows[j + 1][0] is r and rows[j + 1][1] == rows[j][1] + 1:
                j += 1
            parts.append(self._aux_rows(r, p, rows[j][1] + 1))
            i = j + 1
        aux = torch.cat(parts) if len(parts) > 1 else parts[0]
        self.draft.hidden_in[:aux.shape[0]].copy_(self.draft.fc(aux))

    def _consume(self, req, n):
        if n:
            rows = torch.cat(req.spec_aux) if len(req.spec_aux) > 1 else req.spec_aux[0]
            rest = rows[n:]
            req.spec_aux = [rest] if rest.shape[0] else []
        req.spec_dc += n

    def after_normal_step(self, scheduled, starts, offsets, aux=None) -> None:
        for (req, n), s, off in zip(scheduled, starts, offsets):
            if req.finish_reason is not None:
                continue
            self._sync(req, s)
            if req.spec_dc + sum(a.shape[0] for a in req.spec_aux) != s:
                req.spec_dc, req.spec_aux = s, []   # out of step (cannot happen): start over here
            req.spec_aux.append(aux[off:off + n].clone())
        super().after_normal_step(scheduled, starts, offsets)

    def _after_rows(self, part, ids) -> None:
        for j, (r, p, i) in enumerate(part):
            if p == self._end(r) - 1:
                self._prev[i] = self.draft.hidden_out[j].clone()

    def _fill_decode(self, items) -> None:
        h = torch.stack([self._prev[i] for _, i in items])
        self.draft.hidden_in[:h.shape[0]].copy_(h)

    def _after_decode(self, act, ids) -> None:
        for j, i in enumerate(act):
            self._prev[i] = self.draft.hidden_out[j].clone()

    def _to_target(self, ids):
        return self.draft.to_target_ids(ids)

    def propose(self, reqs, ks):
        self._prev = {}
        return super().propose(reqs, ks)

    def after_verify(self, req, start: int, accepted: int, aux_rows) -> None:
        """Positions start .. start+accepted now have valid target K/V: keep their hidden rows."""
        self._sync(req, start)
        req.spec_aux.append(aux_rows)
