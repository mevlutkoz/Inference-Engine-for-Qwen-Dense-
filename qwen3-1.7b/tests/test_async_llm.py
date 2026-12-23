"""AsyncLLM: detokenization, stop strings, n > 1 and cancellation in the API process
(phase 5, sub-step 2).

The reference is the offline LLMEngine with a tokenizer (phase 4): it detokenizes and checks
stop strings inside its own step loop. Through AsyncLLM the same requests must give the same
token ids, the same text (streamed in pieces), the same finish and stop reasons, and the same
logprobs. Batch-invariant mode on both sides makes the comparison exact.
"""

from __future__ import annotations

import asyncio
import gc
import time

import pytest
import torch

from qengine.config import EngineConfig
from qengine.engine.async_llm import AsyncLLM, RequestError
from qengine.engine.core_client import EngineDeadError
from qengine.engine.core_messages import EngineArgs
from qengine.engine.llm_engine import LLMEngine
from qengine.model.qwen3 import build_model
from qengine.sampling import SamplingParams
from qengine.tokenizer import Qwen3Tokenizer
from test_engine import _prompts

M06 = "models/Qwen3-0.6B"
CFG = dict(num_blocks=300, max_batched_tokens=256, max_num_seqs=32)


def _run(loop, coro, timeout=60.0):
    return loop.run_until_complete(asyncio.wait_for(coro, timeout))


@pytest.fixture(scope="module")
def loop():
    lp = asyncio.new_event_loop()
    yield lp
    lp.close()


@pytest.fixture(scope="module")
def offline():
    tok = Qwen3Tokenizer(M06)
    prompts = _prompts(tok)
    del prompts["long_doc"]
    chat = lambda t: tok.encode_chat([{"role": "user", "content": t}], enable_thinking=False)  # noqa: E731
    prompts["turkish"] = chat("Türkçe iki cümleyle İstanbul'u anlat ve sonuna 🇹🇷 ile 🌸 emojilerini koy.")
    prompts["emoji"] = chat("Reply with exactly five different emojis and nothing else.")
    model, _ = build_model(M06, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=True))
    eng = LLMEngine(model, tok.eos_token_ids, tokenizer=tok, **CFG)
    yield tok, prompts, eng
    del eng, model
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def llm(loop, offline):
    tok = offline[0]
    a = AsyncLLM(EngineArgs(model=M06, batch_invariant=True, **CFG), tokenizer=tok)
    _run(loop, a.start(), timeout=300)
    yield a
    _run(loop, a.shutdown())


async def _consume(llm, prompt, params, rid, n=1, delay=0.0):
    """Collect a stream: per sample index, the list of deltas."""
    outs: dict[int, list] = {}
    async for o in llm.generate(prompt, params, rid, n=n):
        outs.setdefault(o.index, []).append(o)
        if delay:
            await asyncio.sleep(delay)
    return outs


def _joined(deltas):
    last = deltas[-1]
    lps = None if deltas[0].logprobs is None else [x for d in deltas for x in d.logprobs]
    return dict(text="".join(d.text for d in deltas), ids=[t for d in deltas for t in d.token_ids],
                finish=last.finish_reason, stop=last.stop_reason, lps=lps, n_out=last.num_output_tokens,
                finished=[d.finished for d in deltas])


def _offline(eng, prompt, params):
    r = eng.generate([prompt], params)[0]
    return dict(text=r.text, ids=r.output_ids, finish=r.finish_reason, stop=r.stop_reason,
                lps=r.logprobs, n_out=len(r.output_ids))


def _cases(tok, prompts, eng):
    """(name, prompt, params): greedy, sampled, logprobs, penalties, and stop strings cut from
    the greedy text at several places (inside a token and across token boundaries)."""
    cases = []
    for name in ("chat_short", "haiku", "math", "turkish", "emoji"):
        cases.append((f"{name}/greedy", prompts[name], SamplingParams(max_new_tokens=40)))
    cases.append(("rope/seeded", prompts["rope"], SamplingParams(max_new_tokens=40, temperature=0.9, top_p=0.9, seed=7)))
    cases.append(("list/logprobs", prompts["list"], SamplingParams(max_new_tokens=30, logprobs=3)))
    cases.append(("haiku/penalty", prompts["haiku"], SamplingParams(max_new_tokens=30, repetition_penalty=1.3)))
    base = SamplingParams(max_new_tokens=60, ignore_eos=True)
    for name in ("chat_short", "turkish"):
        text = _offline(eng, prompts[name], base)["text"]
        for i, (a, b) in enumerate([(5, 8), (11, 15), (20, 21), (30, 37)]):
            stop = text[a:b]
            for inc in (False, True):
                cases.append((f"{name}/stop{i}/{'inc' if inc else 'cut'}", prompts[name], SamplingParams(
                    max_new_tokens=60, ignore_eos=True, stop=[stop, "never-matches-xyz"],
                    include_stop_str_in_output=inc)))
    return cases


def test_stream_matches_offline_engine(llm, offline, loop):
    tok, prompts, eng = offline
    cases = _cases(tok, prompts, eng)
    ref = {name: _offline(eng, p, sp) for name, p, sp in cases}

    async def all_at_once():
        return await asyncio.gather(*[_consume(llm, p, sp, name) for name, p, sp in cases])

    results = _run(loop, all_at_once())
    n_stops = 0
    for (name, _, _), outs in zip(cases, results):
        got = _joined(outs[0])
        exp = ref[name]
        for k in ("text", "ids", "finish", "stop", "lps", "n_out"):
            assert got[k] == exp[k], (name, k, got[k], exp[k])
        assert got["finished"] == [False] * (len(got["finished"]) - 1) + [True], name
        assert all("�" not in d.text for d in outs[0]), name  # never half a character
        n_stops += got["finish"] == "stop"
    assert n_stops >= 12  # the stop-string cases really stopped on their stop string


def test_stop_string_aborts_engine_request(llm, offline, loop):
    """A stop string found in the API process must free the engine's request right away, not
    after max_new_tokens."""
    tok, prompts, eng = offline
    text = _offline(eng, prompts["haiku"], SamplingParams(max_new_tokens=20, ignore_eos=True))["text"]

    async def run():
        out = await _consume(llm, prompts["haiku"], SamplingParams(
            max_new_tokens=3000, ignore_eos=True, stop=[text[8:12]]), "abort-by-stop")
        t0 = time.perf_counter()
        while llm.stats.num_running or llm.stats.num_waiting:  # the abort's stats message
            await asyncio.sleep(0.005)
        return out, time.perf_counter() - t0

    out, dt = _run(loop, run())
    j = _joined(out[0])
    assert j["finish"] == "stop" and j["n_out"] < 20
    assert llm.stats.num_free_blocks == llm.stats.num_blocks and dt < 1.0
    assert llm.num_unfinished == 0


def test_n_samples_match_individual_seeds(llm, offline, loop):
    tok, prompts, eng = offline
    sp = SamplingParams(max_new_tokens=25, temperature=1.0, seed=123)
    outs = _run(loop, _consume(llm, prompts["rope"], sp, "multi", n=3))
    assert sorted(outs) == [0, 1, 2]
    got = [_joined(outs[i]) for i in range(3)]
    for i in range(3):
        exp = _offline(eng, prompts["rope"], SamplingParams(max_new_tokens=25, temperature=1.0, seed=123 + i))
        assert got[i]["ids"] == exp["ids"] and got[i]["text"] == exp["text"]
    assert len({tuple(g["ids"]) for g in got}) == 3  # different seeds, different samples
    greedy = _run(loop, _consume(llm, prompts["math"], SamplingParams(max_new_tokens=10), "multi-g", n=2))
    assert _joined(greedy[0])["ids"] == _joined(greedy[1])["ids"]


def test_slow_consumer_gets_merged_deltas(llm, offline, loop):
    tok, prompts, eng = offline
    sp = SamplingParams(max_new_tokens=40, ignore_eos=True, logprobs=1)
    outs = _run(loop, _consume(llm, prompts["haiku"], sp, "slow", delay=0.05))
    j = _joined(outs[0])
    exp = _offline(eng, prompts["haiku"], sp)
    assert len(outs[0]) < 40  # several engine steps arrived per wake-up and were merged
    assert j["ids"] == exp["ids"] and j["text"] == exp["text"] and j["lps"] == exp["lps"]


def test_cancelled_consumers_free_their_requests(llm, offline, loop):
    tok, prompts, eng = offline
    names = ["chat_short", "haiku", "rope", "list", "math", "turkish", "emoji", "chat_thinking"]
    long = SamplingParams(max_new_tokens=400, ignore_eos=True)
    short = SamplingParams(max_new_tokens=30, ignore_eos=True)

    async def run():
        progress = {n: 0 for n in names}

        async def consumer(i, n):
            sp = long if i % 2 == 0 else short
            outs = []
            async for o in llm.generate(prompts[n], sp, f"cancel-{n}"):
                outs.append(o)
                progress[n] += len(o.token_ids)
            return outs

        tasks = [asyncio.create_task(consumer(i, n)) for i, n in enumerate(names)]
        while min(progress.values()) < 5:
            await asyncio.sleep(0.005)
        for t in tasks[::2]:  # the long ones: as if their HTTP clients went away
            t.cancel()
        done = await asyncio.gather(*tasks[1::2])
        t0 = time.perf_counter()
        while llm.stats.num_running or llm.stats.num_waiting:
            await asyncio.sleep(0.005)
        return done, time.perf_counter() - t0, [t.cancelled() for t in tasks[::2]]

    done, dt, cancelled = _run(loop, run())
    assert all(cancelled)
    for n, outs in zip(names[1::2], done):
        assert _joined(outs)["ids"] == _offline(eng, prompts[n], short)["ids"], n
    assert llm.stats.num_free_blocks == llm.stats.num_blocks and dt < 1.0
    assert llm.num_unfinished == 0


def test_closing_the_generator_aborts(llm, offline, loop):
    tok, prompts, eng = offline

    async def run():
        gen = llm.generate(prompts["haiku"], SamplingParams(max_new_tokens=500, ignore_eos=True), "closed")
        await gen.__anext__()
        await gen.aclose()  # e.g. a client that stops reading the stream
        while llm.stats.num_running or llm.stats.num_waiting:
            await asyncio.sleep(0.005)

    _run(loop, run())
    assert llm.num_unfinished == 0 and llm.stats.num_free_blocks == llm.stats.num_blocks


def test_rejected_requests(llm, offline, loop):
    tok, prompts, eng = offline
    with pytest.raises(RequestError, match="invalid regex"):  # found by the engine core (XGrammar)
        _run(loop, _consume(llm, prompts["math"], SamplingParams(regex="(unclosed"), "bad-regex"))
    with pytest.raises(ValueError, match="empty prompt"):
        _run(loop, _consume(llm, [], SamplingParams(), "empty"))
    with pytest.raises(ValueError, match="limit"):
        _run(loop, _consume(llm, [100] * llm.ready.max_model_len, SamplingParams(), "too-long"))

    async def dup():
        g1 = llm.generate(prompts["math"], SamplingParams(max_new_tokens=50), "dup")
        await g1.__anext__()
        try:
            with pytest.raises(ValueError, match="already in use"):
                await _consume(llm, prompts["math"], SamplingParams(), "dup")
        finally:
            await g1.aclose()

    _run(loop, dup())
    # The engine still serves requests normally.
    out = _run(loop, _consume(llm, prompts["math"], SamplingParams(max_new_tokens=5), "after-errors"))
    assert _joined(out[0])["n_out"] == 5 and llm.num_unfinished == 0


def test_engine_death_fails_open_streams(offline, loop):
    tok, prompts, _ = offline
    a = AsyncLLM(EngineArgs(model=M06, num_blocks=50, cuda_graph=False, max_num_seqs=4), tokenizer=tok)
    _run(loop, a.start(), timeout=300)

    async def run():
        gen = a.generate(prompts["haiku"], SamplingParams(max_new_tokens=500, ignore_eos=True), "dies")
        await gen.__anext__()
        a.client.proc.kill()
        with pytest.raises(EngineDeadError):
            async for _ in gen:
                pass
        with pytest.raises(EngineDeadError):  # new requests fail at once
            await _consume(a, prompts["math"], SamplingParams(), "after-death")

    _run(loop, run())
    _run(loop, a.shutdown())
