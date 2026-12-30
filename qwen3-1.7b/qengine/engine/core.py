"""The engine core process: the GPU loop, alone in its own process (phase 5, sub-step 1).

Why a separate process (vLLM V1's EngineCore): Python runs one thread at a time per process (the
GIL). If HTTP parsing, JSON encoding and detokenization shared a process with the GPU loop, every
millisecond they hold the GIL would delay the next step of ALL running requests. In its own
process the loop only competes with two small I/O threads:

    ZMQ PULL ──▶ input thread  (recv + msgpack decode) ──▶ input_queue ──┐
                                                                         ▼
                 main thread: busy loop   drain inputs ─▶ engine.step() ─▶ build outputs
                                                                         │
    ZMQ PUSH ◀── output thread (msgpack encode + send) ◀── output_queue ◀┘

The I/O threads spend their time inside zmq's send/recv, which release the GIL, and the main
thread spends most of a step waiting for the GPU (`tokens.tolist()`), which releases it too. So
serialization overlaps the GPU work instead of adding to it.

EngineCore (the logic) is separate from run_engine_core (process + sockets + threads), so the
logic can be tested in-process without spawning anything.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
import traceback

import msgspec

from qengine.engine.core_messages import (AbortRequests, AddRequest, CoreInput, EngineArgs, EngineCoreOutput,
                                          EngineCoreOutputs, EngineDead, Ready, SchedulerStats, Shutdown)


class EngineCore:
    """Applies input messages to an LLMEngine and turns each step into one EngineCoreOutputs."""

    def __init__(self, engine):
        self.engine = engine

    def handle(self, msg) -> list[EngineCoreOutput]:
        """Apply one input message. Returns outputs to send right away (a failed add)."""
        if isinstance(msg, AddRequest):
            try:
                self.engine.add_request(msg.prompt_ids, msg.params, msg.request_id)
            except Exception as e:
                # A bad request must not kill the engine: report it to its owner only. (The API
                # process validates first; this catches what only the engine knows, e.g. a regex
                # XGrammar cannot compile.) Any exception, not just ValueError: add_request does
                # no GPU work and puts the request in the queue only after every check, so a
                # failure leaves the engine as it was, while a crash would end the server for all.
                return [EngineCoreOutput(msg.request_id, [], finish_reason="error",
                                         error=str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}")]
        elif isinstance(msg, AbortRequests):
            self.engine.abort(msg.request_ids)
        return []

    def stats(self, step_tokens: int = 0) -> SchedulerStats:
        s = self.engine.scheduler
        return SchedulerStats(len(s.running), len(s.waiting), s.pool.num_free, s.pool.num_blocks,
                              s.num_preemptions, s.prefix_query_tokens, s.prefix_hit_tokens,
                              self.engine.num_steps, step_tokens)

    def step(self) -> list[EngineCoreOutput]:
        """One engine step; an output for every request that got a token in it."""
        self.engine.step()
        outs = []
        # One output per request: one token, or several in a speculative step (phase 7).
        for r, toks in self.engine.last_emitted:
            done = r.finish_reason is not None
            outs.append(EngineCoreOutput(
                r.request_id, list(toks),
                finish_reason=r.finish_reason if done else None,
                stop_reason=r.stop_reason if done and isinstance(r.stop_reason, int) else None,
                # The entry step() appended for this token (one per sampled token).
                logprobs=r.logprobs[-1] if r.logprobs is not None else None,
                num_cached_tokens=r.num_cached_tokens if done else None))
        return outs

    def run_busy_loop(self, input_q: queue.Queue, output_q: queue.Queue) -> None:
        """Until Shutdown: wait for work when idle; otherwise drain inputs, step, send."""
        eng = self.engine
        while True:
            pending: list[EngineCoreOutput] = []
            if not eng.has_unfinished():
                msg = input_q.get()  # idle: block (no busy spinning on an empty engine)
                if isinstance(msg, Shutdown):
                    return
                pending += self.handle(msg)
            while True:  # take everything that arrived during the last step, without waiting
                try:
                    msg = input_q.get_nowait()
                except queue.Empty:
                    break
                if isinstance(msg, Shutdown):
                    return
                pending += self.handle(msg)
            step_tokens = 0
            if eng.has_unfinished():
                pending += self.step()
                step_tokens = sum(eng.last_step_tokens)
            # Sent even when empty: the stats tell the API process about aborts and mid-prompt
            # chunk steps (KV usage for /metrics, the cancellation test).
            output_q.put(EngineCoreOutputs(pending, self.stats(step_tokens), time.monotonic()))


def _build_engine(args: EngineArgs):
    import torch

    from qengine.config import EngineConfig
    from qengine.engine.llm_engine import LLMEngine
    from qengine.model.qwen3 import build_model
    from qengine.tokenizer import Qwen3Tokenizer

    if not os.path.isfile(os.path.join(args.model, "config.json")):
        # Checked up front: the tokenizer's own error does not say which path was wrong.
        raise FileNotFoundError(f"no model at {args.model!r} (config.json not found)")
    torch.manual_seed(args.seed)
    tok = Qwen3Tokenizer(args.model)
    cfg = EngineConfig(cuda_graph=args.cuda_graph, batch_invariant=args.batch_invariant)
    model, _ = build_model(args.model, "cuda", getattr(torch, args.dtype), engine=cfg)
    # detokenize=False: the tokenizer stays for XGrammar only; text is the API process's job.
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=args.num_blocks,
                    max_batched_tokens=args.max_batched_tokens, max_num_seqs=args.max_num_seqs,
                    max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                    enable_prefix_caching=args.enable_prefix_caching, tokenizer=tok, detokenize=False,
                    kv_cache_dtype=kv_cache_dtype(args.kv_cache_dtype))
    eng.fit_max_model_len(explicit=args.max_model_len is not None)
    return eng, tok


def kv_cache_dtype(name: str):
    """vLLM's --kv-cache-dtype names: "auto" (None: the model dtype) or "fp8" / "fp8_e4m3"."""
    import torch  # lazily, like _build_engine: the API process imports this module without torch

    table = {"auto": None, "fp8": torch.float8_e4m3fn, "fp8_e4m3": torch.float8_e4m3fn}
    if name not in table:
        raise ValueError(f"unsupported kv_cache_dtype {name!r}; choose one of {sorted(table)}")
    return table[name]


def run_engine_core(args: EngineArgs, input_addr: str, output_addr: str, parent_pid: int) -> None:
    """Entry point of the spawned engine core process."""
    import signal

    import zmq

    # Ctrl+C in a terminal sends SIGINT to the whole process group, this child included. The API
    # process owns the shutdown (it sends Shutdown and waits), so the child ignores SIGINT
    # instead of dying with a KeyboardInterrupt in the middle of a step. SIGTERM (terminate()
    # from the parent, `kill`) ends it quietly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def _on_sigterm(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)

    ctx = zmq.Context()
    out_sock = ctx.socket(zmq.PUSH)
    out_sock.setsockopt(zmq.LINGER, 1000)  # on exit, give queued messages 1 s to leave
    out_sock.connect(output_addr)
    in_sock = ctx.socket(zmq.PULL)
    in_sock.connect(input_addr)
    enc = msgspec.msgpack.Encoder()
    input_q: queue.Queue = queue.Queue()
    output_q: queue.Queue = queue.Queue()
    stop = threading.Event()  # tells the input thread to return, so its socket can be closed

    def input_thread():
        dec = msgspec.msgpack.Decoder(CoreInput)
        while not stop.is_set():
            if not in_sock.poll(200):
                # Nothing for 200 ms: check that the API process still exists. If it was killed
                # (SIGKILL runs no cleanup), nobody would ever send Shutdown; without this
                # check the orphan would keep the GPU memory forever.
                if os.getppid() != parent_pid:
                    input_q.put(Shutdown())
                    return
                continue
            msg = dec.decode(in_sock.recv(copy=False).buffer)
            input_q.put(msg)
            if isinstance(msg, Shutdown):
                return

    def output_thread():
        while True:
            o = output_q.get()
            if o is None:
                return
            out_sock.send(enc.encode(o), copy=False)

    threads = [threading.Thread(target=f, daemon=True, name=f.__name__) for f in (input_thread, output_thread)]
    try:
        engine, _ = _build_engine(args)
        out_sock.send(enc.encode(Ready(
            model=os.path.basename(os.path.normpath(args.model)), max_model_len=engine.runner.max_model_len,
            num_blocks=engine.cache.pool.num_blocks, block_size=engine.cache.block_size,
            max_num_seqs=engine.scheduler.max_num_seqs, vocab_size=engine.vocab_size,
            eos_token_ids=sorted(engine.eos_token_ids),
            memory={k: int(v) for k, v in engine.memory.items()})))
        for t in threads:
            t.start()
        EngineCore(engine).run_busy_loop(input_q, output_q)
    except BaseException:
        # Unrecoverable (a CUDA error, a bug in step(), a failed model load): tell the API
        # process why, then exit. It fails every open request; restarting is left to whoever
        # runs the server. A zmq socket is not thread-safe, so once the output thread runs, the
        # message goes through its queue (after any outputs already queued).
        dead = EngineDead(traceback.format_exc() if not isinstance(sys.exc_info()[1], SystemExit)
                          else "the engine core was terminated (SIGTERM)")
        if threads[1].is_alive():
            output_q.put(dead)
        else:
            out_sock.send(enc.encode(dead))
        raise
    finally:
        if threads[1].is_alive():
            output_q.put(None)  # the output thread sends what is queued, then stops
            threads[1].join()
        stop.set()  # a zmq socket must be closed by the thread that is not using it any more
        if threads[0].is_alive():
            threads[0].join()
        in_sock.close(linger=0)
        out_sock.close()
        ctx.term()
