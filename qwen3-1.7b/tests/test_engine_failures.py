"""Failures of the engine core process (phase 5, sub-steps 1-2; own module since sub-step 4).

Each test starts its own small engine core. They live in their own module so that no other
module's shared engine (a 300-block engine core with CUDA graphs) is still alive when they start:
on 8 GB, three engines at once ran out of memory when this file ran after test_server.py,
test_reasoning.py and test_structured.py (found in sub-step 4). No model is loaded in this
process; prompts come from the tokenizer alone.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time

import pytest

from qengine.engine.async_llm import AsyncLLM
from qengine.engine.core_client import AsyncEngineClient, EngineDeadError
from qengine.engine.core_messages import EngineArgs
from qengine.sampling import SamplingParams
from qengine.tokenizer import Qwen3Tokenizer

M06 = "models/Qwen3-0.6B"
SMALL = EngineArgs(model=M06, num_blocks=50, cuda_graph=False, max_num_seqs=4)
TOK = Qwen3Tokenizer(M06)
PROMPT = TOK.encode_chat([{"role": "user", "content": "Write a haiku about GPUs."}])


@pytest.fixture
def loop():
    lp = asyncio.new_event_loop()
    yield lp
    lp.close()


def _run(loop, coro, timeout=60.0):
    return loop.run_until_complete(asyncio.wait_for(coro, timeout))


def test_failed_start_reports_traceback(loop):
    client = AsyncEngineClient(EngineArgs(model="models/does-not-exist"))
    try:
        with pytest.raises(EngineDeadError, match="does-not-exist"):
            _run(loop, client.start(), timeout=120)
    finally:
        # Regression: shutdown() used to await a send to the dead child's socket, which waits
        # forever for a peer (zmq PUSH semantics).
        t0 = time.perf_counter()
        _run(loop, client.shutdown())
        assert time.perf_counter() - t0 < 10


def test_killed_engine_core_detected(loop):
    client = AsyncEngineClient(SMALL)

    async def run():
        await client.add_request("k", PROMPT, SamplingParams(max_new_tokens=500, ignore_eos=True))
        await client.get_outputs()
        client.proc.kill()  # SIGKILL: what the OOM killer does; no EngineDead message is sent
        t0 = time.perf_counter()
        with pytest.raises(EngineDeadError, match="exited with code -9"):
            while True:
                await client.get_outputs()
        return time.perf_counter() - t0

    try:
        _run(loop, client.start(), timeout=300)
        assert _run(loop, run()) < 2.0
        with pytest.raises(EngineDeadError):
            _run(loop, client.add_request("k2", PROMPT, SamplingParams()))
    finally:
        _run(loop, client.shutdown())


def test_engine_death_fails_open_streams(loop):
    a = AsyncLLM(SMALL, tokenizer=TOK)

    async def run():
        gen = a.generate(PROMPT, SamplingParams(max_new_tokens=500, ignore_eos=True), "dies")
        await gen.__anext__()
        a.client.proc.kill()
        with pytest.raises(EngineDeadError):
            async for _ in gen:
                pass
        with pytest.raises(EngineDeadError):  # new requests fail at once
            async for _ in a.generate(PROMPT, SamplingParams(), "after-death"):
                pass

    try:
        _run(loop, a.start(), timeout=300)
        _run(loop, run())
    finally:
        _run(loop, a.shutdown())


ORPHAN = """
import asyncio, os, sys
from qengine.engine.core_client import AsyncEngineClient
from qengine.engine.core_messages import EngineArgs

async def main():
    c = AsyncEngineClient(EngineArgs(model=sys.argv[1], num_blocks=50, cuda_graph=False, max_num_seqs=4))
    await c.start()
    print(c.proc.pid, flush=True)
    os.kill(os.getpid(), 9)  # the API process dies without any cleanup

asyncio.run(main())
"""


def _gone(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/status") as f:
            return "\nState:\tZ" in f.read()  # a zombie has exited; only the reaping is left
    except FileNotFoundError:
        return True


def test_orphaned_engine_core_exits():
    p = subprocess.Popen([sys.executable, "-c", ORPHAN, M06], stdout=subprocess.PIPE, text=True,
                         cwd=os.getcwd(), env={**os.environ, "PYTHONPATH": os.getcwd()})
    pid = int(p.stdout.readline())
    p.wait(60)
    assert p.returncode == -9
    deadline = time.monotonic() + 15
    while not _gone(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _gone(pid), "the engine core outlived its API process"
