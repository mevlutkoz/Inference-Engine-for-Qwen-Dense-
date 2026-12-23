"""The API process's handle on the engine core process (phase 5, sub-step 1).

    client = AsyncEngineClient(EngineArgs(model="models/Qwen3-1.7B"))
    ready = await client.start()          # spawn, load the model, capture graphs, handshake
    await client.add_request("r1", prompt_ids, params)
    outs = await client.get_outputs()     # one EngineCoreOutputs per engine step
    await client.abort(["r1"])
    await client.shutdown()

The client binds both sockets and the engine core connects to them, so the addresses exist
before the child starts. ipc:// sockets are files in a private temporary directory (Unix domain
sockets: no TCP stack, no port to collide with another server).

Why "spawn": a forked child inherits the parent's CUDA state, which CUDA does not support. Spawn
starts a fresh interpreter, which imports torch and initializes CUDA itself.

This module imports neither torch nor the engine: the API process stays light.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
import tempfile

import msgspec
import zmq
import zmq.asyncio

from qengine.engine.core_messages import (AbortRequests, AddRequest, CoreOutput, EngineArgs, EngineCoreOutputs,
                                          EngineDead, Ready, Shutdown)
from qengine.sampling.params import SamplingParams


class EngineDeadError(RuntimeError):
    """The engine core process is gone (crashed, killed, or failed to start)."""


class AsyncEngineClient:
    def __init__(self, args: EngineArgs):
        self.args = args
        self.proc: multiprocessing.Process | None = None
        self.ready: Ready | None = None
        self.dead: str | None = None  # why the engine core died, once it has
        self._enc = msgspec.msgpack.Encoder()
        self._dec = msgspec.msgpack.Decoder(CoreOutput)

    async def start(self) -> Ready:
        from qengine.engine.core import run_engine_core  # the child imports the heavy parts, not us

        self._dir = tempfile.mkdtemp(prefix="qengine-")
        in_addr, out_addr = f"ipc://{self._dir}/input", f"ipc://{self._dir}/output"
        self._ctx = zmq.asyncio.Context()
        self._in = self._ctx.socket(zmq.PUSH)
        # No send queue limit: then a non-blocking send fails (zmq.Again) only when no engine
        # core is connected, which _send turns into EngineDeadError. A blocking send would wait
        # forever for a peer that is gone (found the hard way: a shutdown() after a failed start
        # hung the test suite).
        self._in.setsockopt(zmq.SNDHWM, 0)
        self._in.bind(in_addr)
        # A synchronous view of the same socket for the sends: zmq.asyncio's send(NOBLOCK) puts
        # zmq.Again inside the returned future instead of raising it (checked), and a
        # non-blocking send has nothing to await anyway.
        self._in_sync = zmq.Socket.shadow(self._in.underlying)
        self._out = self._ctx.socket(zmq.PULL)
        self._out.bind(out_addr)
        # LINGER 0: on close, drop unsent messages at once. The default (wait forever for a peer
        # to take them) made the process hang at exit when a start had failed and the sockets
        # were never closed (found in sub-step 4); a message for a dead engine is worthless.
        for sock in (self._in, self._out):
            sock.setsockopt(zmq.LINGER, 0)
        mp = multiprocessing.get_context("spawn")
        # daemon: if this process exits normally, multiprocessing terminates the child too. (A
        # SIGKILL runs no cleanup; for that the child watches its parent pid, see core.py.)
        self.proc = mp.Process(target=run_engine_core, name="EngineCore", daemon=True,
                               args=(self.args, in_addr, out_addr, os.getpid()))
        self.proc.start()
        msg = await self._recv()
        if not isinstance(msg, Ready):
            raise RuntimeError(f"expected Ready from the engine core, got {type(msg).__name__}")
        self.ready = msg
        return msg

    async def _recv(self):
        while True:
            # Poll with a timeout instead of waiting forever: a process killed by the OOM killer
            # or SIGKILL sends nothing, and only its exit code tells us.
            if await self._out.poll(500):
                frame = await self._out.recv(copy=False)
                msg = self._dec.decode(frame.buffer)
                if isinstance(msg, EngineDead):
                    self.dead = msg.error
                    raise EngineDeadError(msg.error)
                return msg
            if not self.proc.is_alive():
                self.dead = f"engine core process exited with code {self.proc.exitcode}"
                raise EngineDeadError(self.dead)

    def _check_alive(self) -> None:
        if self.dead is not None:
            raise EngineDeadError(self.dead)

    def _send(self, msg) -> None:
        self._check_alive()
        try:
            self._in_sync.send(self._enc.encode(msg), flags=zmq.NOBLOCK, copy=False)
        except zmq.Again:
            self.dead = "the engine core is not connected (it exited)"
            raise EngineDeadError(self.dead) from None

    async def add_request(self, request_id: str, prompt_ids: list[int], params: SamplingParams) -> None:
        self._send(AddRequest(request_id, prompt_ids, params))

    async def abort(self, request_ids: list[str]) -> None:
        if self.dead is None and request_ids:  # nothing to free in a dead engine
            self._send(AbortRequests(list(request_ids)))

    async def get_outputs(self) -> EngineCoreOutputs:
        """The next step's outputs (in step order)."""
        self._check_alive()
        return await self._recv()

    async def shutdown(self, timeout: float = 30.0) -> None:
        if self.proc is not None and self.proc.is_alive():
            try:
                self._in_sync.send(self._enc.encode(Shutdown()), flags=zmq.NOBLOCK)
            except zmq.ZMQError:  # not connected: it is exiting anyway; the join below waits
                pass
            self.proc.join(timeout)
            if self.proc.is_alive():  # stuck (e.g. inside a CUDA call): stop it the hard way
                self.proc.terminate()
                self.proc.join(5)
                if self.proc.is_alive():
                    self.proc.kill()
                    self.proc.join()
        if hasattr(self, "_ctx"):
            self._in.close(linger=0)
            self._out.close(linger=0)
            self._ctx.term()
            shutil.rmtree(self._dir, ignore_errors=True)
            del self._ctx
