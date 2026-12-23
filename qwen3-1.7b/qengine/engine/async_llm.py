"""AsyncLLM: the engine as the API process sees it (phase 5, sub-step 2).

    llm = AsyncLLM(EngineArgs(model="models/Qwen3-1.7B"))
    await llm.start()
    async for out in llm.generate(prompt_ids, SamplingParams(...), "req-1"):
        print(out.text, end="")          # new text since the previous output

Inside (vLLM V1's AsyncLLM + OutputProcessor):

    generate()  ──AddRequest──▶ engine core          one asyncio.Queue per generate() call
                                    │
    output loop (one task) ◀──EngineCoreOutputs──────┘
        for each request's new token:
            detokenize (IncrementalDetokenizer, unchanged from phase 4)
            stop string?  -> finish here with "stop", send AbortRequests to the engine
            put a RequestOutput (the delta) on the request's queue
    generate() wakes up, merges whatever piled up, yields it

Why text lives here and not in the engine core: decoding and string search for 64 requests are
CPU work that would otherwise sit between two GPU steps. Here they overlap the next step. The
price: when a stop string matches, the engine may already be computing one more token for the
request; that token is dropped when it arrives.

Cancellation: if the consumer stops iterating (client disconnected -> the HTTP handler's task
is cancelled, or the generator is closed), the generator's `finally` sends an abort for every
sub-request that has not finished, so its KV blocks come back within a step.

n > 1: one engine request per sample (`<id>-0`, `<id>-1`, ...); with a seed, sample i uses
seed + i (as vLLM does), so the samples differ but the whole set is reproducible.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import AsyncIterator

from qengine.engine.core_client import AsyncEngineClient, EngineDeadError
from qengine.engine.core_messages import EngineArgs, EngineCoreOutput, SchedulerStats
from qengine.engine.metrics import ServingMetrics
from qengine.sampling.outputs import TokenLogprob
from qengine.sampling.params import SamplingParams
from qengine.tokenizer import Qwen3Tokenizer
from qengine.tokenizer.detokenizer import IncrementalDetokenizer


class RequestError(ValueError):
    """The engine refused the request (e.g. it can never fit in the KV pool)."""


@dataclasses.dataclass
class RequestOutput:
    """What changed for one sample since the previous RequestOutput (a delta)."""

    request_id: str
    index: int                  # which of the n samples
    text: str                   # new text (held-back stop-string candidates excluded)
    token_ids: list[int]        # new token ids
    logprobs: list[TokenLogprob] | None  # one per new token, if asked for
    finished: bool
    finish_reason: str | None   # eos | stop | length | max_model_len
    stop_reason: str | int | None  # the stop string or stop token id that matched
    num_prompt_tokens: int
    num_output_tokens: int      # total so far for this sample
    num_cached_tokens: int | None  # prompt tokens found in the prefix cache (set when finished)

    def merge(self, later: RequestOutput) -> None:
        """Fold a later delta of the same sample into this one (consumer fell behind)."""
        self.text += later.text
        self.token_ids += later.token_ids
        if self.logprobs is not None:
            self.logprobs += later.logprobs
        for f in ("finished", "finish_reason", "stop_reason", "num_output_tokens", "num_cached_tokens"):
            setattr(self, f, getattr(later, f))


class _Seq:
    """API-side state of one engine request."""

    def __init__(self, request_id, index, queue, tokenizer, params, prompt_len, metrics, arrival):
        self.request_id = request_id
        self.metrics = metrics
        self.arrival = self.last_time = arrival
        self.index = index
        self.queue = queue
        self.params = params
        self.prompt_len = prompt_len
        self.detok = IncrementalDetokenizer(tokenizer, params)
        self.num_output = 0
        self.stopped = False  # a stop string matched here; the engine has not been told yet

    def process(self, o: EngineCoreOutput, now: float) -> RequestOutput:
        n_new = 0
        finish_reason, stop_reason = None, None
        for k, t in enumerate(o.new_token_ids):
            n_new += 1
            last = k == len(o.new_token_ids) - 1
            # The engine finished on this token because it is EOS / a stop token id: its text is
            # left out (unless include_stop_str_in_output), as in the offline engine.
            terminated = last and o.finish_reason in ("eos", "stop")
            stop = self.detok.update(t, stop_terminated=terminated)
            if stop is not None:  # a stop string wins, even over "length" on the same token
                finish_reason, stop_reason, self.stopped = "stop", stop, True
                break
        if finish_reason is None and o.finish_reason is not None:
            finish_reason, stop_reason = o.finish_reason, o.stop_reason
        finished = finish_reason is not None
        m = self.metrics
        if n_new:
            (m.ttft if self.num_output == 0 else m.itl).observe(now - self.last_time)
            self.last_time = now
            m.generation_tokens += n_new
        if finished:
            m.e2e.observe(now - self.arrival)
            m.finished[finish_reason] += 1
        self.num_output += n_new
        lps = None
        if self.params.logprobs is not None:
            lps = [o.logprobs] if o.logprobs is not None and n_new else []
        return RequestOutput(
            self.request_id, self.index, self.detok.next_chunk(finished), o.new_token_ids[:n_new], lps,
            finished, finish_reason, stop_reason, self.prompt_len, self.num_output,
            o.num_cached_tokens)


class AsyncLLM:
    def __init__(self, args: EngineArgs, tokenizer: Qwen3Tokenizer | None = None):
        self.args = args
        self.tokenizer = tokenizer or Qwen3Tokenizer(args.model)
        self.client = AsyncEngineClient(args)
        self.stats: SchedulerStats | None = None  # from the latest engine step
        self.metrics = ServingMetrics()
        self.ready = None
        self._seqs: dict[str, _Seq] = {}
        self._loop_task: asyncio.Task | None = None
        self.dead: Exception | None = None

    async def start(self):
        self.ready = await self.client.start()
        self._loop_task = asyncio.create_task(self._output_loop(), name="engine-output-loop")
        return self.ready

    async def shutdown(self) -> None:
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except (asyncio.CancelledError, Exception):
                pass
        await self.client.shutdown()

    @property
    def num_unfinished(self) -> int:
        return len(self._seqs)

    async def _output_loop(self) -> None:
        try:
            while True:
                outs = await self.client.get_outputs()
                now = time.monotonic()  # one receive time for the whole step's outputs
                self.stats = outs.stats
                to_abort = []
                for o in outs.outputs:
                    s = self._seqs.get(o.request_id)
                    if s is None:
                        continue  # finished here already (stop string) or aborted by its caller
                    if o.finish_reason == "error":
                        del self._seqs[o.request_id]
                        s.queue.put_nowait(RequestError(o.error))
                        continue
                    out = s.process(o, now)
                    if out.finished:
                        del self._seqs[o.request_id]
                        if s.stopped and o.finish_reason is None:
                            to_abort.append(o.request_id)  # the engine would keep generating
                    s.queue.put_nowait(out)
                if to_abort:
                    await self.client.abort(to_abort)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # EngineDeadError, or a bug here: fail every open request
            self.dead = e if isinstance(e, EngineDeadError) else EngineDeadError(f"output loop failed: {e!r}")
            for s in self._seqs.values():
                s.queue.put_nowait(self.dead)
            self._seqs.clear()

    async def generate(self, prompt_ids: list[int], params: SamplingParams, request_id: str,
                       n: int = 1) -> AsyncIterator[RequestOutput]:
        if self.dead is not None:
            raise self.dead
        if not prompt_ids:
            raise ValueError("empty prompt")
        if len(prompt_ids) >= self.ready.max_model_len:
            raise ValueError(f"prompt has {len(prompt_ids)} tokens, the model's limit is "
                             f"{self.ready.max_model_len} (prompt + output)")
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        rids = [request_id] if n == 1 else [f"{request_id}-{i}" for i in range(n)]
        if any(r in self._seqs for r in rids):
            raise ValueError(f"request id {request_id!r} is already in use")
        queue: asyncio.Queue = asyncio.Queue()
        arrival = time.monotonic()
        for i, rid in enumerate(rids):
            p = params
            if n > 1 and params.seed is not None:
                p = dataclasses.replace(params, seed=(params.seed + i) % 2**64)
            self._seqs[rid] = _Seq(rid, i, queue, self.tokenizer, p, len(prompt_ids), self.metrics, arrival)
            self.metrics.prompt_tokens += len(prompt_ids)
        try:
            for rid in rids:
                await self.client.add_request(rid, prompt_ids, self._seqs[rid].params)
            remaining = n
            while remaining:
                items = [await queue.get()]
                while not queue.empty():  # the consumer fell behind: send one merged delta
                    items.append(queue.get_nowait())
                merged: dict[int, RequestOutput] = {}
                for it in items:
                    if isinstance(it, Exception):
                        raise it
                    if it.index in merged:
                        merged[it.index].merge(it)
                    else:
                        merged[it.index] = it
                for out in merged.values():
                    remaining -= out.finished
                    yield out
        finally:
            # Reached on normal completion, on an error, and when the caller stops iterating
            # (cancelled task, closed generator): abort whatever is still running.
            open_ids = [r for r in rids if r in self._seqs]
            for r in open_ids:
                del self._seqs[r]
            if open_ids and self.dead is None:
                try:
                    await self.client.abort(open_ids)
                except EngineDeadError:
                    pass
