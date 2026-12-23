"""Phase 5 demo: the engine as an OpenAI-compatible server, used with the official openai client.

    terminal 1:  uv run python scripts/serve.py               (Qwen3-1.7B on 127.0.0.1:8000)
    terminal 2:  uv run python scripts/demo_phase5.py

1. Streaming chat with thinking on: the reasoning (dim) and the answer arrive as separate fields.
2. Tool calling: the model calls get_weather, we "run" it, the model answers from the result.
3. JSON schema with thinking on: free reasoning, then an answer that must match the schema.
4. A few lines of /metrics.
"""

from __future__ import annotations

import argparse
import json

import httpx2 as httpx
import openai
import pydantic

DIM, RESET, BOLD = "\033[2m", "\033[0m", "\033[1m"


def stream_chat(client, model):
    print(f"{BOLD}1. Streaming chat, thinking on{RESET}")
    stream = client.chat.completions.create(
        model=model, stream=True, max_tokens=1500,
        messages=[{"role": "user", "content": "Bir trende 3 vagon var, her vagonda 42 yolcu. 17 kişi iniyor. Kaç yolcu kaldı?"}])
    in_answer = False
    for chunk in stream:
        if not chunk.choices:
            continue
        d = chunk.choices[0].delta
        r = (d.model_extra or {}).get("reasoning")
        if r:
            print(f"{DIM}{r}{RESET}", end="", flush=True)
        if d.content:
            if not in_answer:
                print(f"\n{BOLD}answer:{RESET} ", end="")
                in_answer = True
            print(d.content, end="", flush=True)
    print("\n")


def tools(client, model):
    print(f"{BOLD}2. Tool calling{RESET}")
    weather = {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    messages = [{"role": "user", "content": "İzmir'de ve Ankara'da hava şu an nasıl?"}]
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}
    r = client.chat.completions.create(model=model, messages=messages, tools=[weather], max_tokens=300,
                                       temperature=0, extra_body=no_think)
    msg = r.choices[0].message
    print(f"finish_reason={r.choices[0].finish_reason}")
    if not msg.tool_calls:
        print("the model answered without calling a tool:", msg.content, "\n")
        return
    messages.append(msg.model_dump(exclude_none=True, include={"role", "content", "tool_calls"}))
    fake = {"İzmir": 24, "Izmir": 24, "Ankara": 15}
    for t in msg.tool_calls:
        args = json.loads(t.function.arguments)
        print(f"  call {t.id}: {t.function.name}({args})")
        result = {"city": args["city"], "temp_c": fake.get(args["city"], 20), "sky": "sunny"}
        messages.append({"role": "tool", "tool_call_id": t.id, "content": json.dumps(result, ensure_ascii=False)})
    r = client.chat.completions.create(model=model, messages=messages, tools=[weather], max_tokens=300,
                                       temperature=0, extra_body=no_think)
    print(f"answer: {r.choices[0].message.content}\n")


class City(pydantic.BaseModel):
    name: str
    country: str
    population_millions: float
    famous_for: list[str]


def json_schema(client, model):
    print(f"{BOLD}3. JSON schema after thinking{RESET}")
    r = client.chat.completions.create(
        model=model, max_tokens=2000, seed=0,
        messages=[{"role": "user", "content": "Describe Istanbul as JSON."}],
        response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": City.model_json_schema()}})
    m = r.choices[0].message
    print(f"{DIM}reasoning: {len(m.model_extra['reasoning'] or '')} characters{RESET}")
    print(City.model_validate_json(m.content), "\n")


def metrics(base):
    print(f"{BOLD}4. /metrics (excerpt){RESET}")
    for line in httpx.get(f"{base}/metrics").text.splitlines():
        if line.startswith(("qengine_kv_cache_usage", "qengine_generation_tokens_total",
                            "qengine_time_to_first_token_seconds_count", "qengine_time_to_first_token_seconds_sum",
                            "qengine_request_success_total")):
            print(" ", line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    client = openai.OpenAI(base_url=f"{args.base_url}/v1", api_key="unused")
    model = client.models.list().data[0].id
    print(f"server model: {model}\n")
    stream_chat(client, model)
    tools(client, model)
    json_schema(client, model)
    metrics(args.base_url)


if __name__ == "__main__":
    main()
