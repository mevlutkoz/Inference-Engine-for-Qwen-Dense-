"""The OpenAI-compatible server, end to end with the official `openai` client (phase 5, sub-step 3).

A real server (scripts/serve.py) runs in its own process group, with its engine core, on a free
port; this process holds an offline LLMEngine with the same settings as the reference.
Batch-invariant mode on both sides: the server's results must be token- and text-identical.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import time
from typing import Literal

import httpx2 as httpx  # the HTTP client the openai package ships with (httpx2, an httpx fork)
import openai
import pydantic
import pytest
import torch

from qengine.config import EngineConfig
from qengine.engine.llm_engine import LLMEngine
from qengine.model.qwen3 import build_model
from qengine.sampling import SamplingParams
from qengine.tokenizer import Qwen3Tokenizer

M06 = "models/Qwen3-0.6B"
NAME = "Qwen3-0.6B"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
QUESTIONS = [
    "Türkiye'nin başkenti neresidir? Kısaca açıkla.", "Write a haiku about GPUs.",
    "What is 17 * 23? Answer with the number only.", "List three prime numbers greater than 100.",
    "Explain rotary position embeddings in two sentences.", "İstanbul'u iki cümleyle anlat. 🌸",
    "Give one tip for writing clean Python.", "What does a KV cache store?",
] + [f"Give me fact number {i} about the number {i * 7}." for i in range(8)]  # 16


class WeatherArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")
    city: str
    unit: Literal["celsius", "fahrenheit"] = "celsius"


class TimeArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid")
    timezone: str


TOOL_WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city",
                                                 "parameters": WeatherArgs.model_json_schema()}}
TOOL_TIME = {"type": "function", "function": {"name": "get_time", "description": "Current time in a timezone",
                                              "parameters": TimeArgs.model_json_schema()}}
ARGS = {"get_weather": WeatherArgs, "get_time": TimeArgs}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    log = open(os.path.join(os.environ.get("TMPDIR", "/tmp"), f"qengine-test-server-{port}.log"), "w")
    proc = subprocess.Popen(
        [sys.executable, "scripts/serve.py", "--model", M06, "--port", str(port), "--num-blocks", "300",
         "--max-batched-tokens", "256", "--max-num-seqs", "32", "--batch-invariant", "--log-level", "warning"],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)  # own process group
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 300
    while True:
        try:
            if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError(f"server did not start, see {log.name}")
        time.sleep(0.5)
    yield base
    os.killpg(proc.pid, signal.SIGINT)  # what Ctrl+C in a terminal does
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        pytest.fail("the server did not shut down within 30 s of SIGINT")
    log.close()


@pytest.fixture(scope="module")
def client(server):
    return openai.OpenAI(base_url=f"{server}/v1", api_key="unused", max_retries=0, timeout=120)


@pytest.fixture(scope="module")
def offline():
    tok = Qwen3Tokenizer(M06)
    model, _ = build_model(M06, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=True))
    eng = LLMEngine(model, tok.eos_token_ids, num_blocks=300, max_batched_tokens=256, max_num_seqs=32,
                    tokenizer=tok)
    yield tok, eng
    del eng, model
    gc.collect()
    torch.cuda.empty_cache()


def _chat_ids(tok, q):
    return tok.encode_chat([{"role": "user", "content": q}], enable_thinking=False)


def _ref(eng, ids, params):
    return eng.generate([ids], params)[0]


def _metrics(base) -> dict:
    out = {}
    for line in httpx.get(f"{base}/metrics").text.splitlines():
        if line and not line.startswith("#"):
            k, v = line.split()
            out[k.removeprefix("qengine_")] = float(v)
    return out


def _wait_idle(base, timeout=5.0) -> float:
    t0 = time.perf_counter()
    while True:
        m = _metrics(base)
        if m.get("num_requests_running") == 0 and m.get("num_requests_waiting") == 0 \
                and m["kv_blocks_free"] == m["kv_blocks_total"]:
            return time.perf_counter() - t0
        if time.perf_counter() - t0 > timeout:
            pytest.fail(f"engine not idle after {timeout} s: {m}")
        time.sleep(0.01)


# --------------------------------------------------------------------------------- basics

def test_health_and_models(server, client):
    assert httpx.get(f"{server}/health").status_code == 200
    models = client.models.list().data
    assert [m.id for m in models] == [NAME]


def test_concurrent_chat_identical_to_offline(server, offline):
    """Success criterion 2: 16 concurrent greedy chats through HTTP == the library."""
    tok, eng = offline

    async def run():
        ac = openai.AsyncOpenAI(base_url=f"{server}/v1", api_key="unused", max_retries=0)
        rs = await asyncio.gather(*[ac.chat.completions.create(
            model=NAME, messages=[{"role": "user", "content": q}], max_tokens=40, temperature=0,
            extra_body=NO_THINK) for q in QUESTIONS])
        await ac.close()
        return rs

    rs = asyncio.run(run())
    for q, r in zip(QUESTIONS, rs):
        ids = _chat_ids(tok, q)
        ref = _ref(eng, ids, SamplingParams(max_new_tokens=40))
        c = r.choices[0]
        assert c.message.content == ref.text, q
        assert c.message.role == "assistant"
        assert c.finish_reason == {"eos": "stop", "length": "length"}[ref.finish_reason]
        assert r.usage.prompt_tokens == len(ids) and r.usage.completion_tokens == len(ref.output_ids)
        assert r.usage.total_tokens == len(ids) + len(ref.output_ids)


def test_chat_stream_matches_non_stream(client):
    kw = dict(model=NAME, messages=[{"role": "user", "content": QUESTIONS[5]}], max_tokens=60,
              temperature=0, extra_body=NO_THINK)
    full = client.chat.completions.create(**kw)
    chunks = list(client.chat.completions.create(**kw, stream=True, stream_options={"include_usage": True}))
    assert chunks[0].choices[0].delta.role == "assistant"
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == full.choices[0].message.content
    finishes = [c.choices[0].finish_reason for c in chunks if c.choices]
    assert finishes[-1] == full.choices[0].finish_reason and set(finishes[:-1]) == {None}
    assert chunks[-1].choices == [] and chunks[-1].usage.completion_tokens == full.usage.completion_tokens
    assert all(c.id == chunks[0].id for c in chunks)


def test_completions_text_and_token_prompts(client, offline):
    tok, eng = offline
    prompt = "The three laws of thermodynamics are"
    ids = tok.encode(prompt)
    ref = _ref(eng, ids, SamplingParams(max_new_tokens=30, ignore_eos=True))
    for p in (prompt, ids):
        r = client.completions.create(model=NAME, prompt=p, max_tokens=30, temperature=0,
                                      extra_body={"ignore_eos": True})
        assert r.choices[0].text == ref.text and r.choices[0].finish_reason == "length"
        assert r.usage.prompt_tokens == len(ids)
        stream = list(client.completions.create(model=NAME, prompt=p, max_tokens=30, temperature=0,
                                                stream=True, extra_body={"ignore_eos": True}))
        assert "".join(c.choices[0].text for c in stream) == ref.text


def test_logprobs(client, offline):
    tok, eng = offline
    q = QUESTIONS[1]
    ref = _ref(eng, _chat_ids(tok, q), SamplingParams(max_new_tokens=20, ignore_eos=True, logprobs=3))
    r = client.chat.completions.create(model=NAME, messages=[{"role": "user", "content": q}], max_tokens=20,
                                       temperature=0, logprobs=True, top_logprobs=3,
                                       extra_body={**NO_THINK, "ignore_eos": True})
    content = r.choices[0].logprobs.content
    assert len(content) == len(ref.logprobs) == 20
    for got, exp in zip(content, ref.logprobs):
        assert got.logprob == exp.logprob
        assert bytes(got.bytes) == tok.token_bytes(exp.token_id)
        assert [t.logprob for t in got.top_logprobs] == [lp for _, lp in exp.top]
        assert [bytes(t.bytes) for t in got.top_logprobs] == [tok.token_bytes(i) for i, _ in exp.top]
    # The raw bytes of the sampled tokens rebuild the text exactly. Special tokens are the
    # exception: with ignore_eos the model goes on past <|im_end|>, and skip_special_tokens
    # leaves those out of the text but not out of the logprobs.
    special = {"<|im_end|>", "<|endoftext|>"}
    assert b"".join(bytes(t.bytes) for t in content if t.token not in special) == \
        r.choices[0].message.content.encode()
    # Completions format.
    c = client.completions.create(model=NAME, prompt="Hello, my name is", max_tokens=5, temperature=0, logprobs=2)
    lp = c.choices[0].logprobs
    assert len(lp.tokens) == len(lp.token_logprobs) == len(lp.top_logprobs) == 5
    assert all(len(t) <= 2 for t in lp.top_logprobs) and lp.text_offset[0] == 0


def test_defaults_come_from_generation_config(client, offline):
    """No sampling parameters in the request: Qwen3's temperature 0.6, top-p 0.95, top-k 20."""
    tok, eng = offline
    q = QUESTIONS[0]
    ref = _ref(eng, _chat_ids(tok, q), SamplingParams(max_new_tokens=30, temperature=0.6, top_p=0.95,
                                                      top_k=20, seed=5))
    r = client.chat.completions.create(model=NAME, messages=[{"role": "user", "content": q}], max_tokens=30,
                                       seed=5, extra_body=NO_THINK)
    assert r.choices[0].message.content == ref.text


def test_n_samples_and_stop_strings(client, offline):
    tok, eng = offline
    q = QUESTIONS[4]
    ids = _chat_ids(tok, q)
    r = client.chat.completions.create(model=NAME, messages=[{"role": "user", "content": q}], max_tokens=40,
                                       temperature=1.0, seed=11, n=3, extra_body=NO_THINK)
    assert [c.index for c in r.choices] == [0, 1, 2]
    n_out = 0
    for i, c in enumerate(r.choices):
        # top_p and top_k were not sent: the server takes them from generation_config.json.
        exp = _ref(eng, ids, SamplingParams(max_new_tokens=40, temperature=1.0, top_p=0.95, top_k=20, seed=11 + i))
        assert c.message.content == exp.text
        n_out += len(exp.output_ids)
    # Usage counts the prompt once and the tokens of all n samples (OpenAI's convention).
    assert r.usage.prompt_tokens == len(ids) and r.usage.completion_tokens == n_out
    greedy = _ref(eng, ids, SamplingParams(max_new_tokens=40, ignore_eos=True)).text
    stop = greedy[10:14]
    r = client.chat.completions.create(model=NAME, messages=[{"role": "user", "content": q}], max_tokens=40,
                                       temperature=0, stop=[stop], extra_body={**NO_THINK, "ignore_eos": True})
    c = r.choices[0]
    assert c.finish_reason == "stop" and c.message.content == greedy[:greedy.find(stop)]
    assert c.model_extra["stop_reason"] == stop


class Person(pydantic.BaseModel):
    name: str
    age: int
    city: str


def test_response_format_json_schema(client):
    schema = Person.model_json_schema()
    for i in range(8):
        r = client.chat.completions.create(
            model=NAME, messages=[{"role": "user", "content": "Invent a person living in Turkey. Reply in JSON."}],
            max_tokens=200, temperature=1.0, seed=i,
            response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": schema}},
            extra_body=NO_THINK)
        Person.model_validate_json(r.choices[0].message.content)  # raises if invalid
        assert r.choices[0].finish_reason == "stop"
    r = client.chat.completions.create(
        model=NAME, messages=[{"role": "user", "content": "Describe a cat as a JSON object."}], max_tokens=200,
        temperature=1.0, seed=3, response_format={"type": "json_object"}, extra_body=NO_THINK)
    assert isinstance(json.loads(r.choices[0].message.content), dict)


def test_errors_use_openai_format(server, client):
    msgs = [{"role": "user", "content": "hi"}]
    with pytest.raises(openai.NotFoundError):
        client.chat.completions.create(model="gpt-4o", messages=msgs)
    bad = [
        dict(temperature=-1), dict(logit_bias={"5": 1.0}), dict(max_tokens=10**6),
        dict(top_logprobs=3), dict(extra_body={"top_k": -5}), dict(n=0),
        # Tools (sub-step 5 replaced the earlier "tools are not supported" case): a named tool
        # that is not in tools, a tool with no name, and tools combined with a response format.
        dict(tools=[TOOL_WEATHER], tool_choice={"type": "function", "function": {"name": "nope"}}),
        dict(tools=[{"type": "function", "function": {"parameters": {}}}]),
        dict(tools=[TOOL_WEATHER], response_format={"type": "json_object"}),
        dict(response_format={"type": "json_schema", "json_schema": {"name": "x"}}),
    ]
    for kw in bad:
        with pytest.raises(openai.BadRequestError):
            client.chat.completions.create(model=NAME, messages=msgs, **kw)
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model=NAME, messages=[])
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model=NAME, messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x"}}]}])
    with pytest.raises(openai.BadRequestError):
        client.completions.create(model=NAME, prompt="x", echo=True)
    with pytest.raises(openai.BadRequestError):
        client.completions.create(model=NAME, prompt=[10**7])
    with pytest.raises(openai.BadRequestError, match="invalid regex"):  # used to kill the engine core
        client.chat.completions.create(model=NAME, messages=msgs, extra_body={"structured_outputs": {"regex": "(x"}})
    r = httpx.post(f"{server}/v1/chat/completions", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["code"] == 400
    # The server is still healthy and serving.
    assert client.chat.completions.create(model=NAME, messages=msgs, max_tokens=3).usage.completion_tokens == 3


# ----------------------------------------------------------------------------- cancellation

def test_disconnected_streams_free_kv(server):
    """Success criterion 3: 32 streams closed mid-generation -> every KV block back within 1 s."""
    assert _wait_idle(server) < 5
    body = {"model": NAME, "max_tokens": 3000, "temperature": 0, "stream": True, "ignore_eos": True,
            "messages": [{"role": "user", "content": "Write a very long story."}], **NO_THINK}

    async def run():
        async with httpx.AsyncClient(timeout=60) as ac:
            async def one(i):
                b = {**body, "messages": [{"role": "user", "content": f"Write a very long story, #{i}."}]}
                async with ac.stream("POST", f"{server}/v1/chat/completions", json=b) as r:
                    assert r.status_code == 200
                    n = 0
                    async for line in r.aiter_lines():
                        n += line.startswith("data: ")
                        if n >= 5:
                            return  # leaving the block closes the connection mid-stream
            await asyncio.gather(*[one(i) for i in range(32)])

    asyncio.run(run())
    busy = _metrics(server)
    dt = _wait_idle(server)
    assert dt < 1.0, (dt, busy)


def test_disconnected_non_stream_request_aborts(server):
    body = {"model": NAME, "max_tokens": 3000, "temperature": 0, "ignore_eos": True,
            "messages": [{"role": "user", "content": "Count to ten thousand."}], **NO_THINK}
    with pytest.raises(httpx.ReadTimeout):
        httpx.post(f"{server}/v1/chat/completions", json=body, timeout=1.0)  # gives up after 1 s
    assert _wait_idle(server) < 1.0


# --------------------------------------------------------------------- reasoning (sub-step 4)

THINK_Q = [{"role": "user", "content": "What is 17 * 23?"}]
QWEN_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)  # the server's generation_config defaults


def _split_raw(raw: str):
    """What the reasoning parser must produce from the raw output text."""
    assert raw.startswith("<think>") and "</think>" in raw, raw[:200]
    i = raw.index("</think>")
    return raw[len("<think>"):i].strip("\n"), raw[i + len("</think>"):].lstrip("\n")


def test_reasoning_is_split_from_the_answer(client, offline):
    tok, eng = offline
    ids = tok.encode_chat(THINK_Q, enable_thinking=True)
    raw = _ref(eng, ids, SamplingParams(max_new_tokens=1500, seed=1, **QWEN_SAMPLING))
    assert raw.finish_reason == "eos"
    exp_r, exp_c = _split_raw(raw.text)
    assert exp_r and exp_c
    kw = dict(model=NAME, messages=THINK_Q, max_tokens=1500, seed=1)
    m = client.chat.completions.create(**kw).choices[0].message
    assert m.model_extra["reasoning"] == exp_r and m.model_extra["reasoning_content"] == exp_r
    assert m.content == exp_c
    r = c = ""
    for ch in client.chat.completions.create(**kw, stream=True):
        if ch.choices:
            d = ch.choices[0].delta
            assert d.model_extra.get("reasoning") == d.model_extra.get("reasoning_content")
            r += d.model_extra.get("reasoning") or ""
            c += d.content or ""
    assert (r, c) == (exp_r, exp_c)


def test_reasoning_off_truncated_and_hidden(client, offline):
    tok, eng = offline
    # enable_thinking=False: the template pre-fills an empty think block, all output is content.
    m = client.chat.completions.create(model=NAME, messages=THINK_Q, max_tokens=50, temperature=0,
                                       extra_body=NO_THINK).choices[0].message
    assert m.model_extra["reasoning"] is None
    assert m.content == _ref(eng, _chat_ids(tok, THINK_Q[0]["content"]), SamplingParams(max_new_tokens=50)).text
    # Cut off while thinking: the reasoning so far, no content.
    r = client.chat.completions.create(model=NAME, messages=THINK_Q, max_tokens=12, seed=1)
    assert r.choices[0].finish_reason == "length" and r.choices[0].message.content is None
    raw = _ref(eng, tok.encode_chat(THINK_Q, enable_thinking=True),
               SamplingParams(max_new_tokens=12, seed=1, **QWEN_SAMPLING)).text
    assert r.choices[0].message.model_extra["reasoning"] == raw[len("<think>"):].strip("\n")
    # include_reasoning=False drops it, the answer stays.
    full = client.chat.completions.create(model=NAME, messages=THINK_Q, max_tokens=1500, seed=1)
    hidden = client.chat.completions.create(model=NAME, messages=THINK_Q, max_tokens=1500, seed=1,
                                            extra_body={"include_reasoning": False})
    assert hidden.choices[0].message.model_extra["reasoning"] is None
    assert hidden.choices[0].message.content == full.choices[0].message.content


def test_json_schema_applies_after_thinking(client):
    """With thinking on, the schema constrains only the answer: the model still reasons first."""
    schema = Person.model_json_schema()
    for seed in range(4):
        r = client.chat.completions.create(
            model=NAME, messages=[{"role": "user", "content": "Invent a person living in Turkey. Reply in JSON."}],
            max_tokens=2000, seed=seed,
            response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": schema}})
        c = r.choices[0]
        assert c.finish_reason == "stop", c
        assert c.message.model_extra["reasoning"]  # it did think
        Person.model_validate_json(c.message.content)


# ------------------------------------------------------------------------- tools (sub-step 5)

TOOL_Q = [{"role": "user", "content": "What's the weather in Paris and in Ankara right now?"}]


def _offline_tool_ref(tok, eng, messages, think, **req_kw):
    """What the server must return: the same request mapped by the same protocol code, run on
    the offline engine, split by the same parsers."""
    from qengine.server.api_server import load_generation_defaults
    from qengine.server.protocol import ChatCompletionRequest, message_dicts, to_sampling_params
    from qengine.server.reasoning import Qwen3ReasoningParser, prompt_reasoning_state
    from qengine.server.tools import Qwen3ToolParser
    req = ChatCompletionRequest(model=NAME, messages=messages, chat_template_kwargs={"enable_thinking": think},
                                **req_kw)
    tools, _ = req.active_tools()
    ids = tok.encode_chat(message_dicts(req.messages), tools=tools or None, enable_thinking=think)
    state = prompt_reasoning_state(ids)
    out = _ref(eng, ids, to_sampling_params(req, load_generation_defaults(M06), len(ids), 4784, None, state))
    _, c = Qwen3ReasoningParser(state).feed(out.text, out.output_ids, True)
    tp = Qwen3ToolParser()
    c, _ = tp.feed(c, True)
    return out, c, [(x.name, x.arguments) for x in tp.calls]


@pytest.mark.parametrize("think", [False, True])
def test_tool_calls_match_offline_stream_and_non_stream(client, offline, think):
    tok, eng = offline
    kw = dict(tools=[TOOL_WEATHER, TOOL_TIME], tool_choice="required", seed=0, max_tokens=1500)
    raw, exp_content, exp_calls = _offline_tool_ref(tok, eng, TOOL_Q, think, **kw)
    assert raw.finish_reason == "eos" and exp_calls, raw.text[-300:]
    r = client.chat.completions.create(model=NAME, messages=TOOL_Q, extra_body={"chat_template_kwargs": {"enable_thinking": think}}, **kw)
    c = r.choices[0]
    assert c.finish_reason == "tool_calls"
    assert [(t.function.name, t.function.arguments) for t in c.message.tool_calls] == exp_calls
    assert all(t.type == "function" and t.id.startswith("call_") for t in c.message.tool_calls)
    assert len({t.id for t in c.message.tool_calls}) == len(exp_calls)
    assert (c.message.content or "") == exp_content
    assert bool(c.message.model_extra["reasoning"]) is think
    # Streaming: the pieces add up to the same calls; id and name come once, in the first piece.
    calls, content, finish = {}, "", None
    for ch in client.chat.completions.create(model=NAME, messages=TOOL_Q, stream=True,
                                             extra_body={"chat_template_kwargs": {"enable_thinking": think}}, **kw):
        if not ch.choices:
            continue
        d = ch.choices[0].delta
        content += d.content or ""
        for t in d.tool_calls or []:
            if t.index not in calls:
                assert t.id and t.function.name
                calls[t.index] = [t.function.name, ""]
            else:
                assert t.id is None and t.function.name is None
            calls[t.index][1] += t.function.arguments or ""
        finish = ch.choices[0].finish_reason or finish
    assert [tuple(calls[i]) for i in sorted(calls)] == exp_calls
    assert content == exp_content and finish == "tool_calls"


def test_multi_turn_with_tool_results(client, offline):
    """The client runs the tools and sends the results back; the model answers from them."""
    tok, eng = offline
    kw = dict(tools=[TOOL_WEATHER], seed=0, max_tokens=300, temperature=0)
    first = client.chat.completions.create(model=NAME, messages=TOOL_Q, tool_choice="required", extra_body=NO_THINK, **kw)
    msg = first.choices[0].message
    history = TOOL_Q + [msg.model_dump(exclude_none=True, include={"role", "content", "tool_calls"})]
    for t in msg.tool_calls:
        city = json.loads(t.function.arguments)["city"]
        history.append({"role": "tool", "tool_call_id": t.id, "content": json.dumps({"city": city, "temp_c": 17})})
    second = client.chat.completions.create(model=NAME, messages=history, extra_body=NO_THINK, **kw)
    c = second.choices[0]
    _, exp_content, exp_calls = _offline_tool_ref(tok, eng, history, False, **kw)
    assert (c.message.content or "") == exp_content and [(t.function.name, t.function.arguments)
                                                          for t in c.message.tool_calls or []] == exp_calls
    assert c.finish_reason == ("tool_calls" if exp_calls else "stop")
    assert "17" in exp_content  # it answered from the tool result


def test_tool_choice_none_and_named(client, offline):
    tok, eng = offline
    # "none": the model does not see the tools at all; plain chat, identical to no tools.
    r = client.chat.completions.create(model=NAME, messages=TOOL_Q, tools=[TOOL_WEATHER], tool_choice="none",
                                       max_tokens=60, temperature=0, extra_body=NO_THINK)
    assert r.choices[0].message.tool_calls is None
    assert r.choices[0].message.content == _ref(eng, _chat_ids(tok, TOOL_Q[0]["content"]),
                                                SamplingParams(max_new_tokens=60)).text
    # Named: exactly one call of that tool, even though the question is about the weather.
    r = client.chat.completions.create(model=NAME, messages=TOOL_Q, tools=[TOOL_WEATHER, TOOL_TIME],
                                       tool_choice={"type": "function", "function": {"name": "get_time"}},
                                       max_tokens=200, seed=0, extra_body=NO_THINK)
    calls = r.choices[0].message.tool_calls
    assert [t.function.name for t in calls] == ["get_time"]
    TimeArgs.model_validate_json(calls[0].function.arguments)


def test_sampled_tool_calls_are_always_valid(server):
    """Success criterion 4: >= 100 tool calls sampled at T=1.0, every one parses and validates."""
    prompts = ["What's the weather in Paris and in Ankara right now?", "Is it raining in Tokyo? Use fahrenheit.",
               "What time is it in Istanbul?", "Weather and local time in New York, please.",
               "İzmir'de hava nasıl?", "Compare the weather in Oslo, Rome and Cairo."]
    choices = ["required", {"type": "function", "function": {"name": "get_weather"}},
               {"type": "function", "function": {"name": "get_time"}}]
    jobs = [(p, choice, think) for p in prompts for choice in choices for think in (False, True)]  # 36 requests

    async def run():
        ac = openai.AsyncOpenAI(base_url=f"{server}/v1", api_key="unused", max_retries=0, timeout=600)

        async def one(k, p, choice, think):
            return await ac.chat.completions.create(
                model=NAME, messages=[{"role": "user", "content": p}], tools=[TOOL_WEATHER, TOOL_TIME],
                tool_choice=choice, temperature=1.0, top_p=1.0, n=4, seed=1000 + k, max_tokens=2500,
                extra_body={"chat_template_kwargs": {"enable_thinking": think}, "top_k": 0})
        try:
            return await asyncio.gather(*(one(k, *j) for k, j in enumerate(jobs)))
        finally:
            await ac.close()

    total = 0
    for (p, choice, _), r in zip(jobs, asyncio.run(run())):
        for c in r.choices:
            assert c.finish_reason == "tool_calls", (p, c)
            assert c.message.tool_calls, (p, c)
            if isinstance(choice, dict):
                assert [t.function.name for t in c.message.tool_calls] == [choice["function"]["name"]]
            for t in c.message.tool_calls:
                ARGS[t.function.name].model_validate_json(t.function.arguments)  # raises if invalid
                total += 1
    assert total >= 100, total
    print(f"\n{total} sampled tool calls, all valid")


# ----------------------------------------------------------------------- metrics (sub-step 6)

def test_metrics_histograms_and_counters(server, client, offline):
    tok, _ = offline
    q = "Count from one to fifty."
    before = _metrics(server)
    client.chat.completions.create(model=NAME, messages=[{"role": "user", "content": q}], max_tokens=20,
                                   temperature=0, extra_body={**NO_THINK, "ignore_eos": True})
    after = _metrics(server)
    d = lambda k: after.get(k, 0) - before.get(k, 0)  # noqa: E731
    assert d("prompt_tokens_total") == len(_chat_ids(tok, q))
    assert d("generation_tokens_total") == 20
    assert d('request_success_total{finished_reason="length"}') == 1
    assert d("time_to_first_token_seconds_count") == 1
    assert d("inter_token_latency_seconds_count") == 19  # one per later token
    assert d("e2e_request_latency_seconds_count") == 1
    # The parts add up: first token + gaps <= whole request.
    assert d("time_to_first_token_seconds_sum") + d("inter_token_latency_seconds_sum") \
        <= d("e2e_request_latency_seconds_sum") + 1e-6
    for h in ("time_to_first_token_seconds", "inter_token_latency_seconds", "e2e_request_latency_seconds"):
        buckets = [v for k, v in after.items() if k.startswith(f"{h}_bucket")]
        assert buckets == sorted(buckets) and buckets[-1] == after[f"{h}_count"]  # cumulative, +Inf = count
