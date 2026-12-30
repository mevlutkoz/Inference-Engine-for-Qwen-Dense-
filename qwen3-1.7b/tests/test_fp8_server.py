"""Phase 6, sub-step 3: Qwen3-4B-Instruct-2507-FP8 served through the phase-5 API.

Success criterion 1 of docs/phase-6-plan.md: the 4B model, which does not fit in 8 GB in bf16,
runs FP8 in our server with default memory settings and answers through the official
`openai` client: plain chat, streaming, and a grammar-enforced tool call. The KV capacity the
server reports is printed (the >= 8k-token part of the criterion is checked after sub-step 4,
the FP8 KV cache).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx2 as httpx
import openai
import pytest
import torch

from tests.test_server import TOOL_WEATHER, WeatherArgs, _free_port, _metrics

MODEL = "models/Qwen3-4B-Instruct-2507-FP8"
NAME = "Qwen3-4B-Instruct-2507-FP8"

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU"),
    pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / MODEL / "model.safetensors").exists(),
                       reason="Qwen3-4B-Instruct-2507-FP8 not downloaded"),
]


@pytest.fixture(scope="module", params=["auto", "fp8"], ids=["bf16-kv", "fp8-kv"])
def server(request):
    port = _free_port()
    log = open(os.path.join(os.environ.get("TMPDIR", "/tmp"), f"qengine-test-fp8-server-{port}.log"), "w")
    # Default memory settings on purpose: the KV pool is sized by profiling, as a user gets it.
    proc = subprocess.Popen([sys.executable, "scripts/serve.py", "--model", MODEL, "--port", str(port),
                             "--max-num-seqs", "16", "--kv-cache-dtype", request.param, "--log-level", "warning"],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 600
    while True:
        try:
            if httpx.get(f"{base}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError(f"server did not start, see {log.name}")
        time.sleep(0.5)
    yield base, request.param
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        pytest.fail("the server did not shut down within 30 s of SIGINT")
    log.close()


@pytest.fixture(scope="module")
def client(server):
    return openai.OpenAI(base_url=f"{server[0]}/v1", api_key="unused", max_retries=0, timeout=300)


def test_4b_fp8_server_reports_its_kv_capacity(server, client):
    base, kv = server
    assert [m.id for m in client.models.list().data] == [NAME]
    blocks = int(_metrics(base)["kv_blocks_total"])
    print(f"\n{kv} KV cache: {blocks} blocks = {blocks * 16} tokens")
    # Success criterion 1 of phase 6: >= 8k tokens of KV with default memory settings (FP8 KV);
    # the bf16 cache only has to hold a long chat.
    assert blocks * 16 >= (8192 if kv == "fp8" else 4096)


def test_4b_fp8_chat_answers_correctly(client):
    r = client.chat.completions.create(model=NAME, temperature=0, max_tokens=64, messages=[
        {"role": "user", "content": "What is the capital of Turkey? Answer with one word."}])
    text = r.choices[0].message.content
    print(f"\nanswer: {text!r}")
    assert "Ankara" in text and r.choices[0].finish_reason == "stop"


def test_4b_fp8_streaming_equals_non_streaming(client):
    msgs = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
    full = client.chat.completions.create(model=NAME, temperature=0, max_tokens=80, messages=msgs)
    chunks = client.chat.completions.create(model=NAME, temperature=0, max_tokens=80, messages=msgs, stream=True)
    streamed = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    # One request alone, greedy, same prompt: the same graph and kernels run both times.
    assert streamed == full.choices[0].message.content and len(streamed) > 20


def test_4b_fp8_tool_call_is_valid(client):
    r = client.chat.completions.create(model=NAME, temperature=0, max_tokens=128, tools=[TOOL_WEATHER], messages=[
        {"role": "user", "content": "What's the weather in İzmir in celsius?"}])
    calls = r.choices[0].message.tool_calls
    assert calls and calls[0].function.name == "get_weather"
    args = WeatherArgs.model_validate(json.loads(calls[0].function.arguments))
    print(f"\ntool call: {calls[0].function.arguments}")
    assert "zmir" in args.city
    # The parser is off for this non-thinking model (--reasoning-parser auto): nothing is
    # reported as reasoning, and the reply ends with the call (it used to run to max_tokens).
    assert r.choices[0].finish_reason == "tool_calls"
    assert not (r.choices[0].message.model_extra or {}).get("reasoning")


@pytest.mark.parametrize("model, thinks", [("Qwen3-0.6B", True), ("Qwen3-1.7B", True),
                                           ("Qwen3-1.7B-FP8", True), ("Qwen3-4B-Instruct-2507-FP8", False)])
def test_reasoning_parser_auto_follows_the_chat_template(model, thinks):
    from qengine.server.reasoning import template_has_reasoning

    cfg = Path(__file__).resolve().parents[1] / "models" / model / "tokenizer_config.json"
    if not cfg.exists():
        pytest.skip(f"{model} not downloaded")
    assert template_has_reasoning(json.loads(cfg.read_text())["chat_template"]) is thinks
