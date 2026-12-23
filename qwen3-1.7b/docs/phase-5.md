# Phase 5: API server

## Summary (3 sentences)

The engine now runs as an OpenAI-compatible HTTP server (`scripts/serve.py`). An asyncio API
process (FastAPI + uvicorn + uvloop) handles HTTP, tokenization, detokenization, stop strings and
the Qwen3 reasoning and tool-call formats. A separate engine core process owns the GPU loop, and
the two talk over ZeroMQ with msgspec messages. With the official `openai` client we get chat and
completions, SSE streaming, `n > 1`, logprobs, structured output, thinking mode with a separate
`reasoning` field, grammar-enforced tool calling, cancellation on disconnect and Prometheus
`/metrics`. Against the in-process engine, the whole API layer costs +0.6% TPOT and +0.85 ms TTFT
at one request, and keeps 99.8% of the throughput at 64 concurrent requests.

## Problem: what was missing before this phase?

After phase 4 the engine was a Python object (`LLMEngine`): only code in the same process could
use it, one call at a time. Real applications talk HTTP and expect OpenAI's API shape. A server
must also:

- accept requests while the GPU is busy;
- stream tokens as they are made;
- notice clients that leave, and free their KV blocks;
- survive bad requests;
- report its state.

Qwen3 adds two output formats that clients do not parse themselves: `<think>...</think>` reasoning
and `<tool_call>` blocks.

If the HTTP server and the GPU loop share one Python process, they share one GIL. Then JSON
encoding, tokenization and detokenization for many streams steal time from the loop that should
launch the next step. That makes every user's inter-token latency (ITL) worse.

## Idea: how did we solve it?

Think of a restaurant. Waiters (the API process) take orders, talk to guests, and bring plates
out. The kitchen (the engine core) only cooks, and orders and plates pass through a hatch (ZMQ).
A guest who leaves is noticed by the waiter, who shouts "cancel table 7" through the hatch.

```
 client ──HTTP──▶  API process (asyncio, uvloop)                 engine core process (GPU)
                   FastAPI routes, validation (400 errors)
                   chat template + tokenize
                   AsyncLLM ── AddRequest / Abort ── ZMQ PUSH ──▶ input thread ─▶ queue
                       ▲                                           busy loop: schedule, step
                       │                                                  │
                   output loop ◀── EngineCoreOutputs ◀── ZMQ PULL ◀── output thread
                   per request: detokenize, stop strings,
                   reasoning parser, tool parser, metrics
 client ◀─SSE──    data: {"delta": ...}  ...  data: [DONE]
```

- Messages are msgspec structs encoded as msgpack. Encoding is 4-8x faster than pickle; a
  64-request step is 3.4 KB and takes a 69 µs round trip.
- The engine core sends one message per step, even an empty one, so the API side always has
  fresh stats for `/metrics`.
- Cancellation: Starlette cancels a streaming response when its client disconnects. For a
  non-streaming request we race the handler against an `http.disconnect` listener. Either way,
  the generator's `finally` sends an Abort.
- Reasoning: the parser splits `<think>` text from the answer, and it switches only after the
  `</think>` **token id** has been generated.
- Tool calls and response formats with thinking on: both are grammars over the answer, wrapped in
  an XGrammar structural tag `<think>` free text `</think>\n\n` FORMAT. So the model can still
  think, and the format is enforced on the answer only.

## Alternatives and SOTA

| Topic | Options | Chosen |
|---|---|---|
| Process layout | one process (asyncio + engine, the early vLLM / TGI router style); **API process + engine core process (vLLM V1, SGLang TokenizerManager/Scheduler)** | API + engine core: the GIL stays out of the GPU loop |
| IPC | multiprocessing queues (pickle); shared memory ring buffer; gRPC; **ZeroMQ + msgpack (vLLM V1)** | ZMQ + msgspec (measured 4-8x faster than pickle) |
| HTTP framework | aiohttp; **FastAPI + uvicorn + uvloop (vLLM, SGLang)** | FastAPI: pydantic validation, the same stack as vLLM |
| Streaming | WebSocket; **SSE (OpenAI)** | SSE: what the OpenAI clients speak |
| Reasoning output | text regex; **token-id state machine** | token id for the switch (a hand-written "</think>" in the answer does not split) |
| Tool calls | regex over the text, hope the JSON is valid (early vLLM hermes); **grammar-constrained (structural tags in vLLM/SGLang, XGrammar)** | grammar: 176/176 sampled calls valid at T=1.0 |
| Metrics | prometheus_client; **hand-written Prometheus text** | hand-written: two metric types, no dependency |
| Load benchmark | `vllm bench serve` (needs vLLM installed); **own client with the same definitions** | own: `benchmarks/serve_bench.py` |

## Decisions we made and why

- **The engine core is spawned, not forked.** A forked child would inherit the parent's CUDA
  and threads state, which is unsafe. The API process never imports torch: it starts in 0.04 s
  and uses 0 bytes of GPU memory.
- **Sends never block.** ZMQ PUSH blocks forever without a peer. We send with NOBLOCK from a
  synchronous shadow socket, so a dead engine raises at once. The client sockets use LINGER 0.
- **A watchdog against orphans.** The engine core checks its parent pid, so it exits if the API
  process is killed. It ignores SIGINT, because Ctrl+C reaches the whole process group and the
  parent shuts it down in order.
- **A bad request never kills the server.** Any exception while adding a request (invalid regex
  or schema, too long) fails only that request with HTTP 400. Before sub-step 3 was fixed, an
  invalid regex killed the engine core.
- **Defaults follow vLLM.**
  - Sampling defaults come from `generation_config.json` (Qwen3: T 0.6, top-p 0.95, top-k 20).
  - A missing `max_tokens` means "until the context is full".
  - `max_model_len` is lowered to the KV pool's capacity unless it was given.
  - Validation errors are 400 in OpenAI's error shape, not FastAPI's 422.
- **`n > 1` is fan-out.** Each sample is its own engine request; with a seed, sample i uses
  seed + i.
- **Reasoning is returned twice.** We send both `reasoning` (vLLM's current name) and
  `reasoning_content` (its former name, also DeepSeek's), with the same value.
- **JSON in structural tags uses compact whitespace.** The tag's own json_schema allowed any
  whitespace, and the 0.6B model looped on "\n  \t\t\t" until max_tokens. Now the engine core
  compiles it with `any_whitespace=False`, like plain JSON requests.
- **Our own tool tag.** The tool part is identical to XGrammar's built-in `qwen_3` template (a
  test compares them). The built-in think part rejects a model that writes `<think>` itself, and
  importing xgrammar would load torch into the API process.
- **Every request with tools is grammar-constrained.** In `auto` mode the text is free until
  `<tool_call>`. `none` hides the tools from the model. Tools plus a response format are refused
  with 400.
- **Metrics are measured in the API process.** They include the engine step, IPC and the output
  loop, but not HTTP, as in vLLM's frontend.

## Code tour: which file does what?

### `qengine/engine/core_messages.py`
`EngineArgs` and the msgspec structs. Input messages are `AddRequest`, `AbortRequests` and
`Shutdown`. Output messages are `Ready`, `EngineCoreOutputs` (one per step, with
`SchedulerStats`) and `EngineDead`. They are tagged and `array_like`: a struct is a msgpack array
without field names.

### `qengine/engine/core.py`
`EngineCore` wraps `LLMEngine`: `handle()` takes messages, `step()` returns
`EngineCoreOutput`s and `run_busy_loop()` blocks when idle. `run_engine_core()` is the child's
main function:
- signal handling;
- the input thread (poll, parent watchdog) and the output thread;
- the Ready handshake;
- `EngineDead` with the traceback if anything fails.

### `qengine/engine/core_client.py`
`AsyncEngineClient` starts the child with spawn, binds the sockets, and waits for Ready. It
then sends and receives without blocking, and turns a dead child into `EngineDeadError` within
0.5 s (SIGKILL test: < 2 s).

### `qengine/engine/async_llm.py`
`AsyncLLM.generate()` is an async generator of `RequestOutput` deltas. It covers:
- validation;
- `n > 1` fan-out;
- per-request queues, with deltas merged when the reader falls behind;
- an abort in `finally`.

The output loop does the API-side work: incremental detokenization, stop strings (a stop string
match finishes the request here and aborts it in the engine), and the metrics.

### `qengine/engine/metrics.py`
Hand-written Prometheus histograms (TTFT, ITL, E2E) and counters (prompt and generated tokens,
finished requests by reason).

### `qengine/server/protocol.py`
Pydantic request models, OpenAI fields plus vLLM extensions (`top_k`, `min_p`, `ignore_eos`,
`structured_outputs`, `chat_template_kwargs`, `include_reasoning`). It refuses what we cannot
honour (`logit_bias`, `echo`, `best_of`, `suffix`). `to_sampling_params()` maps a request to
`SamplingParams` and builds the structural tag for tools or for a format with thinking on.

### `qengine/server/reasoning.py`
`prompt_reasoning_state()` returns closed, open or inside. `Qwen3ReasoningParser` is
streaming-safe: it holds back a partial `</think>` and the trailing newlines.
`reasoning_structural_tag()` builds the think part of a tag.

```python
# the switch happens at the first "</think>" in the text, but only once the
# </think> TOKEN (151668) has been generated
```

### `qengine/server/tools.py`
- `check_tools()` validates `tools` and `tool_choice`.
- `tool_format()` builds the grammar for auto, required (at least one call), named (exactly one)
  and `parallel_tool_calls=false` (stop after the first).
- `Qwen3ToolParser` turns the content stream into `tool_calls` deltas: the first piece of a call
  carries the id and name, later pieces carry argument text. It holds back what may begin
  `}\n</tool_call>`.

### `qengine/server/api_server.py`
`OpenAIServing` provides chat (full and SSE, with the reasoning and tool parsers), completions,
logprobs in both OpenAI shapes, usage, and the disconnect race. `build_app()` provides:
- the lifespan (start and stop the engine);
- the routes `/health`, `/v1/models`, `/metrics`, `/v1/chat/completions` and `/v1/completions`;
- the 400 error handler.

### `qengine/engine/model_runner.py` (fix)
The decode CUDA graph's page-index buffer is now B x min(ceil(max_model_len / 16), num_blocks).
A block shared through the prefix cache appears in every block table that uses it. n=4 fan-out
overflowed the old num_blocks + 1 + B size and killed the engine core (a phase 3 bug).

### Scripts and benchmarks
- `scripts/serve.py` starts the server; `scripts/demo_phase5.py` is the demo client.
- `benchmarks/ipc_bench.py` compares msgspec with pickle and measures the ZMQ round trip.
- `benchmarks/serve_bench.py` is the HTTP load benchmark: closed loop or Poisson, with TTFT,
  TPOT, ITL and E2E at p50/p90/p99.
- `benchmarks/serving_bench.py` gained `--no-stop` and TPOT, for the overhead comparison.

## How the pieces interact (flow diagram)

```
POST /v1/chat/completions (stream=true, tools, thinking on)
  │ pydantic validation ── error? → 400 {"error": {...}}
  │ chat template (tools in the system prompt) → token ids
  │ prompt_reasoning_state → "open"
  │ to_sampling_params → structural tag:  <think> any </think> "\n\n" triggered_tags(<tool_call> ...)
  ▼
AsyncLLM.generate ──AddRequest──▶ engine core: compile grammar (compact JSON) → schedule → steps
  ▲                                         each step: bitmask → sample → EngineCoreOutputs
  │ output loop: detokenize → stop strings → metrics
  ▼
per delta: reasoning parser ──reasoning──▶ delta.reasoning / delta.reasoning_content
                │ content
                ▼
           tool parser ──calls──▶ delta.tool_calls[{index, id, function{name, arguments}}]
                │ text
                ▼
           delta.content
finish: "tool_calls" | "stop" | "length"  →  usage chunk  →  data: [DONE]
client disconnects at any point → task cancelled → finally → AbortRequests → blocks freed
```

## Measurements (before/after table)

All measurements were taken on AC power (balanced profile) with Qwen3-1.7B and a KV pool of
1313 blocks on both sides. Each benchmark is 1 warmup + 5 runs, median.

**Success criterion 5: what the API layer costs.**

The same workload ran in-process and over HTTP:
- prompts of 64-512 tokens, 128 output tokens with ignore_eos, greedy;
- detokenized, with no stop string;
- prompts sent to `/v1/completions` as token ids.

The runs were interleaved: HTTP A1, in-process B1, HTTP A2, in-process B2.

| Concurrency | Metric | In-process (B1 / B2) | HTTP (A1 / A2) | Difference | Limit |
|---|---|---|---|---|---|
| C=1 | TPOT p50 | 10.13 / 10.14 ms | 10.20 / 10.19 ms | +0.6% | ≤ +3% ✓ |
| C=1 | TTFT p50 | 31.7 / 31.9 ms | 32.5 / 32.8 ms | +0.85 ms | ≤ +5 ms ✓ |
| C=1 | throughput | 97.4 / 97.0 tok/s | 96.7 / 96.8 tok/s | -0.5% | - |
| C=64 | throughput | 1788.1 / 1787.2 tok/s | 1781.8 / 1788.8 tok/s | 99.8% | ≥ 95% ✓ |
| C=64 | TTFT p50 | 682.0 / 682.4 ms | 684.3 / 683.9 ms | +2 ms | - |
| C=64 | ITL p50 / p99 | 17.65 / 175.7 ms | 17.67 / 176.2 ms | ~0 | - |

C=1 runs at 91.3-91.7% of the bandwidth ceiling in-process (phase 2 result).

**A finding: stop strings delay the first visible text.** At C=1 over HTTP, TTFT p50 is 69.5 ms
with the 19-character stop string `"@@never@@ </answer>"`, against 32.5 ms without it.

- **Cause:** the phase 4 detokenizer holds back the last `len(stop) - 1` characters, so the
  first text leaves only after ~4-5 tokens. vLLM uses the same fixed rule.
- **What it does not affect:** tokens are not delayed, so TPOT is unchanged (9.88 ms).
- **Why the comparison excludes it:** the in-process benchmark stamps tokens, not text, so the
  overhead comparison above uses no stop string.

**Open-loop (Poisson arrivals), HTTP, 200 requests:**

| Rate | Throughput | TTFT p50 / p99 | TPOT p50 / p99 | ITL p50 / p99 | E2E p50 |
|---|---|---|---|---|---|
| 4 req/s | 493.2 tok/s | 37.4 / 103.2 ms | 12.09 / 13.93 ms | 11.23 / 41.38 ms | 1576.7 ms |
| 10 req/s | 1173.3 tok/s | 48.1 / 137.8 ms | 16.48 / 20.02 ms | 13.36 / 57.13 ms | 2164.7 ms |

**IPC (sub-step 1):**

| Outputs per message | Size | msgspec encode / decode | pickle dumps / loads | ZMQ round trip p50 |
|---|---|---|---|---|
| 1 | 98 B | 0.2 / 0.4 µs | 1.8 / 1.4 µs | 49.9 µs |
| 64 | 3439 B | 2.3 / 6.6 µs | 13.3 / 10.6 µs | 68.9 µs |
| 64 with 5 logprobs each | 8495 B | 8.1 / 23.2 µs | 50.2 / 35.1 µs | 130.6 µs |

**Success criteria (docs/phase-5-plan.md section 6):**

| Criterion | Measured |
|---|---|
| 1. openai client end to end | chat and completions, stream and non-stream, models, reasoning, tool calls: tests in `tests/test_server.py` |
| 2. 16 concurrent greedy chats identical to the offline engine | yes (batch-invariant mode on both sides) |
| 3. 32 disconnected streams free their blocks within 1 s | yes (the free block count returns to its starting value) |
| 4. tool-call arguments valid | 176/176 at T=1.0 (required and named tools, thinking on and off) |
| 5. API overhead | see the table above: all three limits met |
| 6. suite green, VRAM | suite 493 passed; engine core 6584 MiB (nvidia-smi, CUDA context included), in-process peak 5.91-5.97 GiB as in phase 4, API process 0 MiB |

Server start-up with Qwen3-1.7B, until `/health` is 200: about 8 s.

## Try it yourself (commands)

```bash
# terminal 1: the server (Qwen3-1.7B, 127.0.0.1:8000)
uv run python scripts/serve.py
# terminal 2: the demo (thinking stream, tool calls, JSON schema, metrics)
uv run python scripts/demo_phase5.py

# any OpenAI client works:
curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "Qwen3-1.7B", "messages": [{"role": "user", "content": "Merhaba!"}], "stream": true}'
curl -s localhost:8000/metrics | grep -v '^#'

# load benchmarks (server running)
uv run python benchmarks/serve_bench.py --concurrency 1,64 --label my_run
uv run python benchmarks/serve_bench.py --request-rate 8 --num-requests 200 --label my_poisson
```

## Open questions / known limitations

- **Stop strings delay visible text by up to `len(stop) - 1` characters** (above). A smarter rule
  would hold back only the end of the text that really is the start of a stop string. That
  should cut the delay to ~0 in almost all cases, with the same correctness. It is a phase 4
  detokenizer change, not made in this phase.
- **Tools cannot be combined with `response_format`** (400). Combining them needs one grammar
  that allows either a tool call or the format.
- **A tool call cut off by `max_tokens`** is returned with partial arguments and
  `finish_reason: "length"`.
- **Reasoning split at a hand-built "</think>".** If the model writes "</think>" out of smaller
  tokens inside its reasoning and the real token comes later, the split happens at the
  hand-built one. vLLM's parser has the same limit.
- **n > 1 siblings do not share prefix-cache blocks** when they are admitted in the same step;
  only later requests hit the cache.
- **What is not supported:** `logit_bias`, `echo`, `best_of`, `suffix`, images and other
  non-text content, and the Responses API.
- **One engine core and one API process.** Data parallelism (several engine cores) and several
  API processes are not needed on one 8 GB GPU.
- **Metrics exclude HTTP time.** They are measured in the API process; the benchmark client's
  numbers include it.
