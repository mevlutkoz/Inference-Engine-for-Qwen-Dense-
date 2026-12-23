"""Engine core process and IPC (phase 5, sub-step 1).

- LLMEngine.abort: waiting, preempted and running requests; survivors are unaffected; every
  block, penalty slot and request entry comes back.
- Through the process boundary (spawned engine core, ZMQ + msgpack): token ids, seeded samples
  and logprobs are identical to the in-process engine (batch-invariant mode on both sides, so
  "identical" can be exact whatever the batches look like).
- Aborts free all KV blocks; a bad request is reported without killing the engine; a crashed,
  killed or orphaned engine core is detected.
"""

from __future__ import annotations

import asyncio
import gc
import os
import subprocess
import sys
import time

import pytest
import torch

from qengine.config import EngineConfig
from qengine.engine.core_client import AsyncEngineClient, EngineDeadError
from qengine.engine.core_messages import EngineArgs
from qengine.engine.llm_engine import LLMEngine
from qengine.engine.request import RequestStatus
from qengine.model.qwen3 import build_model
from qengine.sampling import SamplingParams
from qengine.tokenizer import Qwen3Tokenizer
from test_engine import _prompts

M06 = "models/Qwen3-0.6B"
CFG = dict(num_blocks=300, max_batched_tokens=256, max_num_seqs=32)
ARGS = EngineArgs(model=M06, batch_invariant=True, **CFG)


@pytest.fixture(scope="module")
def loop():
    lp = asyncio.new_event_loop()  # one loop for the module: the client's sockets live on it
    yield lp
    lp.close()


@pytest.fixture(scope="module")
def setup():
    tok = Qwen3Tokenizer(M06)
    base = _prompts(tok)
    del base["long_doc"]  # ~970 tokens: too big for the small pool of the abort test
    chat = lambda t: tok.encode_chat([{"role": "user", "content": t}])  # noqa: E731
    extra = [chat(f"Give me fact number {i} about the number {i * 7}.") for i in range(9)]
    prompts = list(base.values()) + extra  # 16 prompts
    model, _ = build_model(M06, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=True))
    yield tok, prompts, model
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _mixed_params():
    """Greedy, seeded sampling, penalties and logprobs: everything that must survive the trip."""
    out = []
    for i in range(16):
        kind = i % 4
        if kind == 0:
            p = SamplingParams(max_new_tokens=24, ignore_eos=True)
        elif kind == 1:
            p = SamplingParams(max_new_tokens=24, temperature=0.8, top_p=0.95, top_k=40, seed=1000 + i)
        elif kind == 2:
            p = SamplingParams(max_new_tokens=24, repetition_penalty=1.2, presence_penalty=0.5, logprobs=5)
        else:
            p = SamplingParams(max_new_tokens=24, temperature=1.0, seed=i, logprobs=0, min_tokens=4)
        out.append(p)
    return out


@pytest.fixture(scope="module")
def reference(setup):
    """The in-process engine's results for the mixed batch (same engine settings)."""
    tok, prompts, model = setup
    eng = LLMEngine(model, tok.eos_token_ids, **CFG)
    reqs = eng.generate(prompts, _mixed_params())
    ref = {str(i): (r.output_ids, r.finish_reason, r.logprobs) for i, r in enumerate(reqs)}
    del eng
    gc.collect()
    return ref


@pytest.fixture(scope="module")
def core(loop):
    client = AsyncEngineClient(ARGS)
    loop.run_until_complete(client.start())
    yield client
    loop.run_until_complete(client.shutdown())


def _run(loop, coro, timeout=60.0):
    """A deadline for every wait on the engine core: a lost message must fail the test, not
    hang the suite (a mutant that dropped the stats message hung it)."""
    return loop.run_until_complete(asyncio.wait_for(coro, timeout))


async def _collect(client, items):
    """Send all requests, then read steps until each one finished."""
    for rid, ids, p in items:
        await client.add_request(rid, ids, p)
    res = {rid: {"ids": [], "lps": [], "finish": None, "out": None} for rid, _, _ in items}
    while any(r["finish"] is None for r in res.values()):
        outs = await client.get_outputs()
        for o in outs.outputs:
            r = res[o.request_id]
            r["ids"] += o.new_token_ids
            if o.logprobs is not None:
                r["lps"].append(o.logprobs)
            if o.finish_reason is not None:
                r["finish"], r["out"] = o.finish_reason, o
    return res


# ------------------------------------------------------------------------- in-process abort

def test_abort_waiting_preempted_and_running(setup):
    tok, prompts, model = setup
    # 40 blocks = 640 token slots for 8 requests that each grow to ~130 tokens: preemption.
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=40, max_batched_tokens=256, max_num_seqs=8)
    ps = [SamplingParams(max_new_tokens=100, ignore_eos=True, repetition_penalty=1.1 if i % 3 == 0 else 1.0)
          for i in range(8)]
    alone = [eng.generate([prompts[i]], ps[i])[0].output_ids for i in range(8)]
    reqs = [eng.add_request(prompts[i], ps[i], request_id=f"r{i}") for i in range(8)]
    for _ in range(400):
        eng.step()
        preempted = [r for r in reqs if r.status is RequestStatus.WAITING and r.num_preemptions > 0]
        running = [r for r in reqs if r.status is RequestStatus.RUNNING]
        if preempted and len(running) >= 2:
            break
    else:
        pytest.fail("the test setup produced no preemption")
    late = eng.add_request(prompts[8], SamplingParams(max_new_tokens=10), request_id="late")  # never admitted
    victims = [preempted[0], running[-1], late]
    assert any(v.params.repetition_penalty != 1.0 for v in victims) or eng.sampler.num_slots_in_use
    aborted = eng.abort([v.request_id for v in victims] + ["no-such-id"])
    assert set(aborted) == set(victims)
    assert all(v.status is RequestStatus.FINISHED and v.finish_reason == "abort" for v in victims)
    assert eng.abort([v.request_id for v in victims]) == []  # a second abort is a no-op
    finished = []
    while eng.has_unfinished():
        finished += eng.step()
    survivors = [r for r in reqs if r not in victims]
    assert set(finished) == set(survivors)  # aborted requests never come back as finished
    for r in survivors:
        assert r.output_ids == alone[reqs.index(r)], r.request_id
    pool = eng.cache.pool
    assert pool.num_free == pool.num_blocks
    assert eng.sampler.num_slots_in_use == 0 and eng.requests == {}
    assert not eng.scheduler.running and not eng.scheduler.waiting


# ----------------------------------------------------------------- through the engine core process

def test_outputs_identical_through_process(core, setup, reference, loop):
    _, prompts, _ = setup
    items = [(str(i), prompts[i], p) for i, p in enumerate(_mixed_params())]
    res = _run(loop, _collect(core, items))
    for rid, (ids, finish, lps) in reference.items():
        assert res[rid]["ids"] == ids, rid
        assert res[rid]["finish"] == finish, rid
        if lps is not None:
            assert res[rid]["lps"] == lps, rid  # floats are exact: msgpack carries float64
        else:
            assert res[rid]["lps"] == []
        assert res[rid]["out"].num_cached_tokens is not None


def test_ready_handshake(core):
    r = core.ready
    # Usable blocks: block 0 is the permanent null block (padding target), never handed out.
    assert r.num_blocks == CFG["num_blocks"] - 1 and r.block_size == 16 and r.max_num_seqs == 32
    assert r.vocab_size == 151936 and set(r.eos_token_ids) == {151643, 151645}


def test_stop_token_id_through_process(core, setup, loop):
    _, prompts, _ = setup
    greedy = _run(loop, _collect(core, [("s0", prompts[1], SamplingParams(max_new_tokens=20))]))
    tok3 = greedy["s0"]["ids"][3]
    first = greedy["s0"]["ids"].index(tok3)  # the stop token may also appear earlier
    res = _run(loop, _collect(core, [("s1", prompts[1], SamplingParams(
        max_new_tokens=20, stop_token_ids=[tok3]))]))
    assert res["s1"]["ids"] == greedy["s0"]["ids"][:first + 1]
    assert res["s1"]["finish"] == "stop" and res["s1"]["out"].stop_reason == tok3


async def _abort_run(client, prompts):
    p = SamplingParams(max_new_tokens=2000, ignore_eos=True)
    rids = [f"a{i}" for i in range(12)]
    for i, rid in enumerate(rids):
        await client.add_request(rid, prompts[i], p)
    seen: set[str] = set()
    while len(seen) < 8:  # most requests are decoding (12 * ~2000 tokens cannot all fit)
        outs = await client.get_outputs()
        seen |= {o.request_id for o in outs.outputs}
        assert all(o.finish_reason is None for o in outs.outputs)
    t0 = time.perf_counter()
    await client.abort(rids)
    while True:
        outs = await client.get_outputs()
        s = outs.stats
        if s.num_running == 0 and s.num_waiting == 0:
            return time.perf_counter() - t0, s


def test_abort_through_process_frees_all_blocks(core, setup, loop):
    _, prompts, _ = setup
    dt, stats = _run(loop, _abort_run(core, prompts), timeout=30)
    assert stats.num_free_blocks == stats.num_blocks
    assert dt < 1.0, dt  # the plan's criterion (one step is ~10 ms)
    # The engine keeps working afterwards.
    res = _run(loop, _collect(core, [("after", prompts[0], SamplingParams(max_new_tokens=5))]))
    assert len(res["after"]["ids"]) == 5


def test_bad_request_reported_engine_survives(core, setup, loop):
    _, prompts, _ = setup
    # Longer than the whole KV pool, hence than max_model_len, which the engine core lowers to
    # what the pool holds (fit_max_model_len).
    huge = [100] * (CFG["num_blocks"] * 16 + 10)
    res = _run(loop, _collect(core, [("bad", huge, SamplingParams())]))
    assert res["bad"]["finish"] == "error" and "max_model_len" in res["bad"]["out"].error
    # Grammars XGrammar cannot compile: each one used to kill the engine core (RuntimeError).
    bad = {"re": SamplingParams(regex="(unclosed"), "js": SamplingParams(json_schema={"type": "nonsense"}),
           "eb": SamplingParams(grammar="root ::= undefined_rule")}
    res = _run(loop, _collect(core, [(k, prompts[0], p) for k, p in bad.items()]))
    assert res["re"]["out"].error.startswith("invalid regex")
    assert res["js"]["out"].error.startswith("invalid JSON schema")
    assert res["eb"]["out"].error.startswith("invalid grammar")
    res = _run(loop, _collect(core, [("good", prompts[0], SamplingParams(max_new_tokens=3))]))
    assert res["good"]["finish"] == "length"


# --------------------------------------------------------------------------- failure handling

SMALL = EngineArgs(model=M06, num_blocks=50, cuda_graph=False, max_num_seqs=4)


def test_failed_start_reports_traceback(loop):
    client = AsyncEngineClient(EngineArgs(model="models/does-not-exist"))
    with pytest.raises(EngineDeadError, match="does-not-exist"):
        loop.run_until_complete(client.start())
    # Regression: shutdown() used to await a send to the dead child's socket, which waits
    # forever for a peer (zmq PUSH semantics).
    t0 = time.perf_counter()
    loop.run_until_complete(client.shutdown())
    assert time.perf_counter() - t0 < 10


def test_killed_engine_core_detected(setup, loop):
    _, prompts, _ = setup
    client = AsyncEngineClient(SMALL)
    loop.run_until_complete(client.start())

    async def run():
        await client.add_request("k", prompts[0], SamplingParams(max_new_tokens=500, ignore_eos=True))
        await client.get_outputs()
        client.proc.kill()  # SIGKILL: what the OOM killer does; no EngineDead message is sent
        t0 = time.perf_counter()
        with pytest.raises(EngineDeadError, match="exited with code -9"):
            while True:
                await client.get_outputs()
        return time.perf_counter() - t0

    dt = _run(loop, run())
    assert dt < 2.0, dt
    with pytest.raises(EngineDeadError):
        loop.run_until_complete(client.add_request("k2", prompts[0], SamplingParams()))
    loop.run_until_complete(client.shutdown())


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
