"""OpenAI-compatible HTTP server (phase 5, sub-step 3).

    uv run python scripts/serve.py --model models/Qwen3-1.7B --port 8000

    GET  /health                 200, or 503 once the engine core is dead
    GET  /v1/models              the served model
    GET  /metrics                Prometheus text: running/waiting requests, KV usage (more in sub-step 6)
    POST /v1/completions         prompt (text or token ids) -> text
    POST /v1/chat/completions    messages -> chat template -> text

Streaming uses Server-Sent Events: the response stays open and every piece is one
`data: <json>\\n\\n` line, ended by `data: [DONE]`.

    client                      this process (asyncio + uvloop)              engine core
    POST stream=true ─────────▶ validate, chat template, tokenize
                                llm.generate() ── AddRequest ─────────────▶ steps
    data: {"delta":"Mer"} ◀──── delta ◀── output loop ◀── tokens ◀────────── ...
    data: {"delta":"haba"} ◀─── ...
    (client closes the tab) ──▶ the response task is cancelled -> generator finally -> abort

Cancellation: for a streaming response Starlette watches the connection and cancels the
streaming task when the client goes away. A non-streaming request has no stream to cancel, so
the handler races generation against a disconnect listener (vLLM's `with_cancellation`); if the
client leaves first, the generation task is cancelled, which aborts the engine request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import msgspec
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from qengine.engine.async_llm import AsyncLLM, RequestError, RequestOutput
from qengine.engine.core_client import EngineDeadError
from qengine.server.protocol import (ChatCompletionRequest, CompletionRequest, message_dicts,
                                     to_sampling_params)
from qengine.server.reasoning import Qwen3ReasoningParser, prompt_reasoning_state
from qengine.server.tools import Qwen3ToolParser

log = logging.getLogger("qengine.server")
_json = msgspec.json.Encoder()

# finish reasons inside the engine -> OpenAI's vocabulary
_FINISH = {"eos": "stop", "stop": "stop", "length": "length", "max_model_len": "length"}
_LONG_PROMPT_CHARS = 4096  # longer prompts are tokenized in a worker thread (keeps the loop free)


def _error(status: int, message: str, typ: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": typ, "param": None, "code": status}},
                        status_code=status)


def _sse(obj) -> bytes:
    return b"data: " + _json.encode(obj) + b"\n\n"


def load_generation_defaults(model_dir: str) -> dict:
    """Sampling defaults from generation_config.json (only the keys we can apply)."""
    path = Path(model_dir) / "generation_config.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    keys = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty",
            "frequency_penalty")
    return {k: raw[k] for k in keys if k in raw}


class _ChatParser:
    """Reasoning parser, then (when the request has tools) the tool parser on the content."""

    def __init__(self, reasoning: Qwen3ReasoningParser, tools: Qwen3ToolParser | None):
        self.reasoning, self.tools = reasoning, tools

    def feed(self, o: RequestOutput):
        r, c = self.reasoning.feed(o.text, o.token_ids, o.finished)
        if self.tools is None:
            return r, c, []
        c, calls = self.tools.feed(c, o.finished)
        return r, c, calls

    def finish_reason(self, engine_reason: str) -> str:
        reason = _FINISH[engine_reason]
        # OpenAI reports "tool_calls" when the model stopped after calling tools; a cut-off
        # ("length") stays, since the last call may be incomplete.
        if reason == "stop" and self.tools is not None and self.tools.calls:
            return "tool_calls"
        return reason


class OpenAIServing:
    """Request handling shared by the endpoints; one instance per server."""

    def __init__(self, llm: AsyncLLM, served_model_name: str, defaults: dict, reasoning_parser: bool = True):
        self.llm = llm
        self.reasoning_parser = reasoning_parser
        self.tok = llm.tokenizer
        self.model_name = served_model_name
        self.defaults = defaults

    # ------------------------------------------------------------------ helpers

    def _check_model(self, name: str) -> JSONResponse | None:
        if name not in (self.model_name, self.llm.args.model):
            return _error(404, f"the model {name!r} does not exist (served: {self.model_name!r})",
                          "not_found_error")
        return None

    async def _encode(self, text: str) -> list[int]:
        if len(text) > _LONG_PROMPT_CHARS:
            return await asyncio.to_thread(self.tok.encode, text)
        return self.tok.encode(text)

    def _token_str(self, token_id: int) -> tuple[str, list[int]]:
        b = self.tok.token_bytes(token_id)
        # A token can be part of a UTF-8 character; its text shows U+FFFD then (as vLLM does),
        # and `bytes` keeps the exact value.
        return b.decode("utf-8", errors="replace"), list(b)

    def _chat_logprobs(self, lps) -> list[dict]:
        out = []
        for lp in lps:
            s, b = self._token_str(lp.token_id)
            top = []
            for tid, v in lp.top:
                ts, tb = self._token_str(tid)
                top.append({"token": ts, "logprob": v, "bytes": tb})
            out.append({"token": s, "logprob": lp.logprob, "bytes": b, "top_logprobs": top})
        return out

    def _completion_logprobs(self, lps, offset: int) -> dict:
        tokens, token_lps, tops, offsets = [], [], [], []
        for lp in lps:
            s, _ = self._token_str(lp.token_id)
            tokens.append(s)
            token_lps.append(lp.logprob)
            top = {}
            for tid, v in lp.top:
                top.setdefault(self._token_str(tid)[0], v)
            tops.append(top)
            offsets.append(offset)
            offset += len(s)
        return {"tokens": tokens, "token_logprobs": token_lps, "top_logprobs": tops, "text_offset": offsets}

    @staticmethod
    def _usage(prompt_len: int, finals: list[RequestOutput]) -> dict:
        completion = sum(o.num_output_tokens for o in finals)
        cached = min((o.num_cached_tokens or 0) for o in finals) if finals else 0
        return {"prompt_tokens": prompt_len, "completion_tokens": completion,
                "total_tokens": prompt_len + completion, "prompt_tokens_details": {"cached_tokens": cached}}

    async def _prepare(self, req, prompt_ids: list[int], num_logprobs, reasoning_state: str = "closed"):
        return to_sampling_params(req, self.defaults, len(prompt_ids), self.llm.ready.max_model_len,
                                  num_logprobs, reasoning_state)

    @staticmethod
    def _reasoning_fields(r: str | None) -> dict:
        # "reasoning" is vLLM's current name; "reasoning_content" its former one (also DeepSeek's),
        # which many clients still read. Both are sent.
        return {"reasoning": r, "reasoning_content": r}

    # ------------------------------------------------------------------ endpoints

    async def chat(self, req: ChatCompletionRequest, raw: Request):
        if (err := self._check_model(req.model)) is not None:
            return err
        kwargs = dict(req.chat_template_kwargs or {})
        try:
            tools, _ = req.active_tools()
            text = self.tok.apply_chat_template(message_dicts(req.messages), add_generation_prompt=True,
                                                tools=tools or None, **kwargs)
            prompt_ids = await self._encode(text)
            num_lp = (req.top_logprobs or 0) if req.logprobs else None
            rstate = prompt_reasoning_state(prompt_ids) if self.reasoning_parser else "closed"
            params = await self._prepare(req, prompt_ids, num_lp, rstate)
        except (ValueError, TypeError) as e:
            return _error(400, str(e))
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        parsers = [_ChatParser(Qwen3ReasoningParser(rstate), Qwen3ToolParser() if tools else None)
                   for _ in range(req.n)]
        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)
            return StreamingResponse(self._chat_stream(rid, created, prompt_ids, params, req.n, include_usage,
                                                       parsers, req.include_reasoning),
                                     media_type="text/event-stream")
        return await _until_disconnect(raw, self._chat_full(rid, created, prompt_ids, params, req.n, parsers,
                                                            req.include_reasoning))

    async def _chat_full(self, rid, created, prompt_ids, params, n, parsers, include_reasoning):
        texts = [""] * n
        reasoning = [""] * n
        lps: list[list] = [[] for _ in range(n)]
        finals: dict[int, RequestOutput] = {}
        try:
            async for o in self.llm.generate(prompt_ids, params, rid, n=n):
                r, c, _ = parsers[o.index].feed(o)
                reasoning[o.index] += r
                texts[o.index] += c
                if o.logprobs:
                    lps[o.index] += o.logprobs
                if o.finished:
                    finals[o.index] = o
        except RequestError as e:
            return _error(400, str(e))
        except EngineDeadError as e:
            return _error(500, f"the engine died: {e}", "internal_server_error")
        choices = []
        for i in range(n):
            f = finals[i]
            p = parsers[i]
            thought = p.reasoning.used_reasoning
            calls = p.tools.calls if p.tools else []
            msg = {"role": "assistant",
                   # No answer after the reasoning (cut off while thinking), or only tool calls:
                   # null, as vLLM and OpenAI do.
                   "content": texts[i] if texts[i] or not (thought or calls) else None,
                   **self._reasoning_fields(reasoning[i] if thought and include_reasoning else None)}
            if calls:
                msg["tool_calls"] = [{"id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": c.arguments}} for c in calls]
            choices.append({
                "index": i,
                "message": msg,
                "logprobs": {"content": self._chat_logprobs(lps[i])} if params.logprobs is not None else None,
                "finish_reason": p.finish_reason(f.finish_reason), "stop_reason": f.stop_reason,
            })
        body = {"id": rid, "object": "chat.completion", "created": created, "model": self.model_name,
                "choices": choices, "usage": self._usage(len(prompt_ids), list(finals.values()))}
        return Response(_json.encode(body), media_type="application/json")

    async def _chat_stream(self, rid, created, prompt_ids, params, n, include_usage, parsers, include_reasoning):
        head = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": self.model_name}

        def chunk(choices, usage=None):
            c = {**head, "choices": choices}
            if usage is not None:
                c["usage"] = usage
            return _sse(c)

        # OpenAI sends the role first, with empty content, once per choice.
        yield chunk([{"index": i, "delta": {"role": "assistant", "content": ""}, "logprobs": None,
                      "finish_reason": None} for i in range(n)])
        finals = []
        try:
            async for o in self.llm.generate(prompt_ids, params, rid, n=n):
                r, c, calls = parsers[o.index].feed(o)
                delta = {}
                if r and include_reasoning:
                    delta.update(self._reasoning_fields(r))
                if c:
                    delta["content"] = c
                if calls:
                    delta["tool_calls"] = [d.to_openai() for d in calls]
                choice = {"index": o.index, "delta": delta,
                          "logprobs": {"content": self._chat_logprobs(o.logprobs)} if o.logprobs else None,
                          "finish_reason": parsers[o.index].finish_reason(o.finish_reason) if o.finished else None}
                if o.finished:
                    choice["stop_reason"] = o.stop_reason
                    finals.append(o)
                elif not delta and not o.logprobs:
                    continue  # nothing to show yet (held-back text, partial character)
                yield chunk([choice])
        except (RequestError, EngineDeadError) as e:
            yield _sse({"error": {"message": str(e), "type": "internal_server_error"
                                  if isinstance(e, EngineDeadError) else "invalid_request_error",
                                  "param": None, "code": 500 if isinstance(e, EngineDeadError) else 400}})
            yield b"data: [DONE]\n\n"
            return
        if include_usage:
            yield chunk([], self._usage(len(prompt_ids), finals))
        yield b"data: [DONE]\n\n"

    async def completion(self, req: CompletionRequest, raw: Request):
        if (err := self._check_model(req.model)) is not None:
            return err
        try:
            prompt_ids = list(req.prompt) if isinstance(req.prompt, list) else await self._encode(req.prompt)
            if not prompt_ids:
                raise ValueError("empty prompt")
            if any(not 0 <= t < self.llm.ready.vocab_size for t in prompt_ids):
                raise ValueError("prompt token id out of range")
            params = await self._prepare(req, prompt_ids, req.logprobs)
        except (ValueError, TypeError) as e:
            return _error(400, str(e))
        rid = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)
            return StreamingResponse(self._completion_stream(rid, created, prompt_ids, params, req.n, include_usage),
                                     media_type="text/event-stream")
        return await _until_disconnect(raw, self._completion_full(rid, created, prompt_ids, params, req.n))

    async def _completion_full(self, rid, created, prompt_ids, params, n):
        texts = [""] * n
        lps: list[list] = [[] for _ in range(n)]
        finals: dict[int, RequestOutput] = {}
        try:
            async for o in self.llm.generate(prompt_ids, params, rid, n=n):
                texts[o.index] += o.text
                if o.logprobs:
                    lps[o.index] += o.logprobs
                if o.finished:
                    finals[o.index] = o
        except RequestError as e:
            return _error(400, str(e))
        except EngineDeadError as e:
            return _error(500, f"the engine died: {e}", "internal_server_error")
        choices = [{"index": i, "text": texts[i],
                    "logprobs": self._completion_logprobs(lps[i], 0) if params.logprobs is not None else None,
                    "finish_reason": _FINISH[finals[i].finish_reason], "stop_reason": finals[i].stop_reason}
                   for i in range(n)]
        body = {"id": rid, "object": "text_completion", "created": created, "model": self.model_name,
                "choices": choices, "usage": self._usage(len(prompt_ids), list(finals.values()))}
        return Response(_json.encode(body), media_type="application/json")

    async def _completion_stream(self, rid, created, prompt_ids, params, n, include_usage):
        head = {"id": rid, "object": "text_completion", "created": created, "model": self.model_name}
        offsets = [0] * n
        finals = []
        try:
            async for o in self.llm.generate(prompt_ids, params, rid, n=n):
                if not o.finished and not o.text and not o.logprobs:
                    continue
                choice = {"index": o.index, "text": o.text,
                          "logprobs": self._completion_logprobs(o.logprobs, offsets[o.index]) if o.logprobs else None,
                          "finish_reason": _FINISH[o.finish_reason] if o.finished else None}
                offsets[o.index] += len(o.text)
                if o.finished:
                    choice["stop_reason"] = o.stop_reason
                    finals.append(o)
                yield _sse({**head, "choices": [choice]})
        except (RequestError, EngineDeadError) as e:
            yield _sse({"error": {"message": str(e), "type": "invalid_request_error", "param": None, "code": 400}})
            yield b"data: [DONE]\n\n"
            return
        if include_usage:
            yield _sse({**head, "choices": [], "usage": self._usage(len(prompt_ids), finals)})
        yield b"data: [DONE]\n\n"


async def _until_disconnect(raw: Request, work):
    """Run a non-streaming handler, cancelling it if the client disconnects first."""
    task = asyncio.ensure_future(work)

    async def listen():
        while True:
            msg = await raw.receive()
            if msg["type"] == "http.disconnect":
                return

    watcher = asyncio.ensure_future(listen())
    try:
        done, _ = await asyncio.wait([task, watcher], return_when=asyncio.FIRST_COMPLETED)
    finally:
        watcher.cancel()
    if task in done:
        return task.result()
    task.cancel()  # the client is gone: cancelling the generator aborts the engine request
    try:
        await task
    except asyncio.CancelledError:
        pass
    return Response(status_code=499)  # nginx's "client closed request"; nobody reads it


def build_app(llm: AsyncLLM, served_model_name: str, defaults: dict, reasoning_parser: bool = True) -> FastAPI:
    serving = OpenAIServing(llm, served_model_name, defaults, reasoning_parser)

    @asynccontextmanager
    async def lifespan(app):
        ready = await llm.start()
        log.warning("engine ready: %s, max_model_len %d, %d KV blocks of %d tokens", ready.model,
                    ready.max_model_len, ready.num_blocks, ready.block_size)
        yield
        await llm.shutdown()

    app = FastAPI(lifespan=lifespan, title="qengine")

    @app.exception_handler(RequestValidationError)
    async def _validation(_, exc: RequestValidationError):
        # FastAPI answers 422 by default; OpenAI (and vLLM) answer 400.
        msgs = "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
        return _error(400, msgs or "invalid request")

    @app.get("/health")
    async def health():
        if llm.dead is not None:
            return _error(503, f"the engine died: {llm.dead}", "internal_server_error")
        return Response(status_code=200)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{
            "id": served_model_name, "object": "model", "created": 0, "owned_by": "qengine",
            "root": llm.args.model, "max_model_len": llm.ready.max_model_len}]}

    @app.get("/metrics")
    async def metrics():
        s = llm.stats
        lines = []

        def gauge(name, help_, value):
            lines.extend([f"# HELP qengine_{name} {help_}", f"# TYPE qengine_{name} gauge", f"qengine_{name} {value}"])

        if s is not None:
            gauge("num_requests_running", "Requests in the running batch.", s.num_running)
            gauge("num_requests_waiting", "Requests waiting (new or preempted).", s.num_waiting)
            gauge("kv_blocks_free", "Free KV blocks (cached prefixes included).", s.num_free_blocks)
            gauge("kv_blocks_total", "Usable KV blocks.", s.num_blocks)
            gauge("kv_cache_usage_perc", "Fraction of KV blocks in use.",
                  f"{1 - s.num_free_blocks / s.num_blocks:.6f}")
        else:  # no step has run yet
            gauge("kv_blocks_total", "Usable KV blocks.", llm.ready.num_blocks)
        lines += llm.metrics.render()
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/v1/chat/completions")
    async def chat(req: ChatCompletionRequest, raw: Request):
        _log_extra(req)
        return await serving.chat(req, raw)

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, raw: Request):
        _log_extra(req)
        return await serving.completion(req, raw)

    return app


def _log_extra(req) -> None:
    if req.model_extra:
        log.warning("ignoring unknown request fields: %s", sorted(req.model_extra))
