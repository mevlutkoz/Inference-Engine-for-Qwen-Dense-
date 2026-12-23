# Phase 5 plan: API server

Status: **approved by the user on 2026-12-23** (the user answered the approval question with
"devam"), including the new dependencies in section 4.3.

## 1. What will we do in this phase?

Wrap the engine in an HTTP server that speaks the OpenAI API, so any application that works with
OpenAI (the official `openai` Python client, LangChain, Open WebUI...) can use our engine just by
changing the base URL. The GPU loop moves into its own process. A separate asyncio process
handles HTTP, tokenization, text streaming, and Qwen3's thinking and tool-call formats. When a
client disconnects, its request is cancelled and its KV blocks are freed.

## 2. Why is it needed?

After phase 4 the engine is complete as a library: `LLMEngine.add_request` / `step()` in one Python
process, called by our own scripts. What is missing for real use:

- **No network interface.** Applications talk HTTP + JSON, not Python calls. The de-facto
  standard is the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) with
  Server-Sent Events (SSE) for streaming.
- **One thread does everything.** If HTTP parsing, JSON encoding and detokenization ran in the same
  process as the GPU loop, they would share one GIL (Python's global lock: only one thread runs
  Python code at a time). The decode step needs ~0.3-0.5 ms of Python work to launch a CUDA graph
  and run the scheduler. Every millisecond the HTTP code holds the GIL delays the next step for
  *all* requests. At C=64 we produce ~1,780 tokens/s, i.e. 1,780 SSE events/s, each one costing
  tens of microseconds of JSON + socket work.
- **No cancellation.** A user who closes the browser tab keeps generating until `max_tokens`,
  holding KV blocks (112 KB per token on Qwen3-1.7B) that waiting requests need.
- **Qwen3 output is not plain text.** In thinking mode the model writes `<think>...</think>`
  before the answer; OpenAI-style clients expect this in a separate `reasoning_content` field.
  Tool calls come as `<tool_call>{"name": ..., "arguments": ...}</tool_call>` text; clients expect
  a structured `tool_calls` list.

## 3. Options and SOTA

### 3.1 Process layout

| Option | What it is | Who uses it | Pros | Cons |
|---|---|---|---|---|
| Single process, engine thread + asyncio thread | HTTP and GPU loop in one process, two threads | vLLM V0 (`AsyncLLMEngine`), many small servers | simplest, no serialization | GIL contention: HTTP work delays GPU steps; measured as a major V0 overhead |
| **Two processes: API frontend + engine core (ZMQ)** | API process: HTTP, tokenize, detokenize, parsers. Engine core: scheduler + GPU busy loop. Messages over ZeroMQ, serialized with msgpack | **vLLM V1 (`AsyncLLM` + `EngineCore`) - SOTA** | GPU loop never waits for HTTP work; detokenization overlaps the GPU; clean crash isolation | IPC serialization cost per step; two processes to start and stop |
| Three processes: tokenizer + scheduler + detokenizer | Separate detokenizer process as well | **SGLang** (`TokenizerManager`, `Scheduler`, `DetokenizerManager`) | detokenization off the API process too | one more hop of latency; gains only for many API workers |
| Multiple API servers to N engine cores | ROUTER/DEALER ZMQ, data parallel | vLLM V1 with `--api-server-count`, DP | scales HTTP and GPUs | we have one GPU and one model replica; no benefit |

### 3.2 IPC transport and serialization

| Option | Who uses it | Pros | Cons |
|---|---|---|---|
| `multiprocessing.Queue` (pickle over a pipe) | simple servers | stdlib | pickle is slow for many small messages; a feeder thread per queue |
| **ZeroMQ (pyzmq) over `ipc://` sockets + msgspec msgpack** | **vLLM V1** | very low latency, zero-copy frames, typed structs decode fast | two new dependencies |
| ZeroMQ + pickle | SGLang | flexible | slower than msgspec for structured messages |
| Shared-memory ring buffer | vLLM (broadcast between workers) | lowest latency | complex; worth it for multi-GPU broadcast, not for our one producer and one consumer |

### 3.3 HTTP stack

| Option | Who uses it | Pros | Cons |
|---|---|---|---|
| **FastAPI + uvicorn (uvloop)** | **vLLM, SGLang, TGI's router uses Rust axum instead** | standard, pydantic validation, async SSE via `StreamingResponse` | FastAPI/pydantic overhead per request (small next to generation time) |
| aiohttp server | older tools | fewer layers | hand-written validation |
| Rust/Go gateway | TGI router, SGLang router, Dynamo | fastest | a different language; outside the learning goal |

### 3.4 Where do detokenization and stop strings run?

| Option | Who uses it | Pros | Cons |
|---|---|---|---|
| In the engine loop (our phase 4 design) | vLLM V0, our `LLMEngine` | stop strings end the request in the same step | detok + string search on the critical path of every step |
| **In the API process; a stop string sends an abort to the engine** | **vLLM V1 (`OutputProcessor`)** | GPU loop does only token work; detokenization overlaps the next step | the engine may run 1-2 extra steps for a request that already hit a stop string (wasted, but invisible to the client) |
| In a separate detokenizer process | SGLang | API process stays light | one more process and hop |

### 3.5 Reasoning and tool-call output

| Option | Who uses it | Pros | Cons |
|---|---|---|---|
| Text parsing only (regex over the output) | early vLLM `hermes` parser, many proxies | simple | a malformed tool call silently becomes text; partial JSON in streams |
| Token-id state machine for `<think>` / `</think>` (single tokens 151667 / 151668 in Qwen3) | vLLM `qwen3` reasoning parser checks token ids | robust: a token cannot be "half a tag" | only works for tags that are single tokens (true here, verified in `tokenizer.json`) |
| **Constrained tool calls with XGrammar structural tags** (free text until a trigger `<tool_call>`, then the arguments must match the tool's JSON schema) | **vLLM / SGLang structural-tag tool calling; XGrammar 0.2.9 ships a built-in `qwen_3` template (verified)** | arguments always parse and match the schema; `tool_choice="required"` and named tools are enforced, not hoped for | grammar cost each step (phase 4: +0.6% at C=1, +7.6% at C=64); thinking section must be handled correctly |

### 3.6 Benchmark client

| Option | Who uses it | Pros | Cons |
|---|---|---|---|
| `vllm bench serve` / SGLang `bench_serving` | industry standard | known metrics and datasets | installing vLLM pulls in a second torch stack; not worth it |
| **Our own async client modelled on `vllm bench serve`** (Poisson arrivals, random or ShareGPT-like lengths, TTFT/TPOT/ITL/E2E p50/p90/p99) | - | no new heavy dependency; same metric definitions | we must make sure our definitions match theirs (documented in the code) |

## 4. Our choice and why

### 4.1 Architecture (vLLM V1 layout)

```
 client ──HTTP/SSE──▶ ┌──────────── API process (asyncio, uvloop) ─────────────┐
                      │ FastAPI routes ─▶ OpenAI request ─▶ SamplingParams      │
                      │ chat template + tokenize                               │
                      │ AsyncLLM.generate(): per-request asyncio.Queue         │
                      │ OutputProcessor: detok, stop strings, logprobs text,   │
                      │                  reasoning parser, tool-call parser    │
                      │ disconnect ─▶ abort                                    │
                      └──────┬────────────────────────────────────▲────────────┘
           ZMQ PUSH (msgpack: add / abort)        ZMQ PULL (msgpack: outputs + stats)
                      ┌──────▼────────────────────────────────────┴────────────┐
                      │ Engine core process (spawned, owns the GPU)            │
                      │ input thread: recv + decode ─▶ queue                   │
                      │ main loop: drain queue ─▶ LLMEngine.step() ─▶ queue    │
                      │ output thread: queue ─▶ encode + send                  │
                      └────────────────────────────────────────────────────────┘
```

- **Two processes, ZMQ + msgspec**, as in vLLM V1. The I/O threads in the engine core do the
  (de)serialization while the main thread waits on the GPU: socket and msgpack calls release the GIL
  around the system call, and `tokens.tolist()` is the only sync in a step.
- The engine core keeps a tokenizer only for XGrammar (grammar compile needs the vocabulary). Text
  work (detokenization, stop strings) moves to the API process. This closes the open item from
  phase 4 (section 9.5). The existing `IncrementalDetokenizer` moves unchanged.
- `LLMEngine` stays usable in-process (offline mode and all phase 1-4 tests). The engine core wraps
  it; it does not fork it.
- Process start: `multiprocessing` with the **spawn** start method (CUDA cannot be used in a forked
  child). A ready handshake carries `max_model_len`, `num_blocks` and the model name to the API
  process. If the engine core dies, the API process fails all open requests with an error and
  `/health` returns 503.

### 4.2 API surface

- `GET /v1/models`, `GET /health`, `GET /metrics` (Prometheus text format, written by hand; it is
  a few lines of text, no client library needed).
- `POST /v1/completions` (prompt as a string or a token list) and `POST /v1/chat/completions`.
  Both support streaming (`stream`, `stream_options.include_usage`) and non-streaming.
- Parameter mapping:
  - OpenAI: `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `n`, `stop`, `seed`,
    `presence_penalty`, `frequency_penalty`, `logprobs` / `top_logprobs`, `response_format`
    (`json_schema`, `json_object`), `tools` / `tool_choice` / `parallel_tool_calls`.
  - vLLM-style extensions: `top_k`, `min_p`, `repetition_penalty`, `min_tokens`, `ignore_eos`,
    `stop_token_ids`, `skip_special_tokens`, `include_stop_str_in_output`,
    `chat_template_kwargs.enable_thinking`, `structured_outputs` (regex, grammar).
  - Defaults come from the model's `generation_config.json` (temperature 0.6, top-p 0.95,
    top-k 20), as vLLM does.
- `n > 1` fans out into n engine requests (with a seed, sample i uses seed + i, as vLLM does).
  Correction found in sub-step 2: the n requests are admitted in the same step, and a block
  enters the prefix cache only after the step that computed it, so each sample prefills the
  prompt itself (vLLM V1 behaves the same way). Only later requests with the same prompt hit
  the cache.
- Errors use the OpenAI error shape. Examples: 400 for a prompt longer than `max_model_len`, 400 for
  invalid parameters (from `SamplingParams` validation).
- **Out of scope** (documented as limitations): `echo` / prompt logprobs, `best_of`, embeddings,
  images, multiple API workers, authentication.

### 4.3 New dependencies (need approval)

| Package | Version | Why | Alternative we rejected |
|---|---|---|---|
| `fastapi` | 0.168.4 | routes, pydantic validation, SSE streaming | aiohttp: hand-written validation |
| `uvicorn` | 0.58.0 | ASGI server | hypercorn: less used |
| `uvloop` | 0.24.0 | faster asyncio event loop (libuv), what vLLM uses | stdlib loop: slower per event |
| `pyzmq` | 27.3.0 | IPC between the two processes | multiprocessing.Queue: pickle + pipe |
| `msgspec` | 0.23.0 | typed msgpack serialization | pickle: slower, unsafe on untrusted data |
| `openai` (dev group) | 3.76.1 | end-to-end tests with the official client; its httpx dependency also drives our benchmark client | none: testing with the real client is a phase 5 success criterion |

`pydantic` (2.14.4) and `jinja2` are already installed. They come with transformers.

### 4.4 Qwen3 reasoning and tools

- **Reasoning parser:** a token-id state machine. Text before token `</think>` (151668) goes to
  `reasoning_content`; text after it goes to `content`; the `<think>` token itself is dropped.
  `enable_thinking=False` makes the template add an empty think block, so the output starts with
  content. Streaming emits `delta.reasoning_content`, then `delta.content`.
- **Tool calls:**
  - The chat template already renders `tools` into the system prompt in the Hermes JSON format:
    `<tool_call>\n{"name": ..., "arguments": ...}\n</tool_call>`. `<tool_call>` and `</tool_call>`
    are single tokens (151657 / 151658).
  - The parser turns each block into an OpenAI `tool_calls` entry (with an id). It also streams
    the call as OpenAI deltas: first the name, then pieces of the arguments.
  - `tool_choice`: `"none"` sends no tools; `"auto"` and `"required"` and named tools are enforced
    with XGrammar's `qwen_3` structural tag (free text until `<tool_call>`, then schema-constrained
    arguments; `required` needs at least one call).
  - **Risk to verify in sub-step 5:** the built-in tag expects the thinking section to start inside
    the prompt (`begin: ""`). Our template does not add `<think>` to the prompt when thinking is
    on, so the model writes it itself. If the built-in tag rejects that, we build our own
    structural tag with the same pieces and explain why.
- **Structured output + thinking** (open item from phase 4): `response_format` grammars apply only
  after `</think>`. This also uses a structural tag: free reasoning, then the schema.

### 4.5 Cancellation

- `request.is_disconnected()` is checked by the streaming generator. Disconnect or task
  cancellation sends `abort(request_id)` to the engine core.
- The engine removes the request from the waiting or running queue, frees its blocks (prefix-cached
  blocks stay cached under LRU), and releases sampler slots and grammar matchers.
- Needed engine change: `LLMEngine.abort(request_id)`. Today `Scheduler.finish` only handles
  running requests.

## 5. Sub-steps

1. **Engine core process and IPC.**
   - Pieces:
     - `qengine/engine/abort` support;
     - msgspec message types (`EngineCoreRequest`, `EngineCoreOutput`, `SchedulerStats`);
     - `EngineCoreProc` (busy loop + input/output threads, spawn, ready handshake, shutdown);
     - `AsyncEngineClient` (asyncio, ZMQ).
   - Tests:
     - token ids through the process boundary == in-process `LLMEngine` (greedy, 16 concurrent
       prompts);
     - abort of waiting, running and preempted requests frees all blocks;
     - engine crash fails open requests.
   - Measure: IPC round-trip and per-step serialization cost.
2. **AsyncLLM frontend and output processing.**
   - `AsyncLLM.generate()` async generator, per-request queues.
   - Detokenization, stop strings (→ abort), logprobs to text, `n` fan-out.
   - Tests:
     - streamed text == offline `LLMEngine` text;
     - stop strings across token splits through the async path;
     - Turkish/emoji streaming;
     - cancellation via `asyncio` task cancel.
3. **HTTP server: OpenAI endpoints.**
   - `qengine/server/` with protocol models, `/v1/models`, `/v1/completions`,
     `/v1/chat/completions` (SSE + non-streaming), `/health`.
   - Parameter mapping and defaults, OpenAI error format, client disconnect → abort.
   - `scripts/serve.py` CLI.
   - Tests with the official `openai` client against a real server on a free port (0.6B): stream
     and non-stream, usage, logprobs, response_format JSON schema, errors.
   - Disconnect test: 32 streams closed early → KV usage back to the starting value.
4. **Qwen3 reasoning parser.** `reasoning_content` streaming and non-streaming,
   `enable_thinking` on/off, JSON schema applied after `</think>` with thinking on.
5. **Tool calling.** Hermes-JSON tool-call parser (streaming deltas), XGrammar `qwen_3` structural
   tag for auto/required/named, `parallel_tool_calls`, multi-turn with `tool` messages. End-to-end
   test with the `openai` client: weather-style tools, streaming and non-streaming, with and
   without thinking; all argument strings parse with `json.loads` and validate against the schema.
6. **Metrics, load benchmark and phase end.**
   - `/metrics`: running/waiting requests, KV usage, prompt/generation token counters, TTFT and
     ITL histograms.
   - `benchmarks/serve_bench.py`: Poisson and closed-loop modes, TTFT/TPOT/ITL/E2E p50/p90/p99,
     same definitions as `vllm bench serve`.
   - API overhead vs in-process `LLMEngine` (phase 3/4 `serving_bench.py`, same lengths).
   - nsys/py-spy look at the engine core if overhead is high.
   - `docs/phase-5.md`, BENCHMARKS, demo (`scripts/serve.py` + a client script), glossary,
     questions.

## 6. Success criteria

1. **The official `openai` client works end to end.** Chat (stream and non-stream), completions
   and models work. Thinking mode returns `reasoning_content`. Tool calling works (stream and
   non-stream). Automated tests cover all of these.
2. **Same results as the library.** Greedy outputs through the server are token-identical to
   in-process `LLMEngine` for 16 concurrent prompts.
3. **Cancellation frees memory.** After 32 streams are disconnected mid-generation, the engine's
   free block count returns to its starting value within 1 s. The `/metrics` KV usage confirms it.
4. **Tool calls are valid.** With `tool_choice="required"` or a named tool, 100% of generated
   argument strings parse and validate against the tool's schema (at least 100 sampled calls at
   T=1.0).
5. **The API layer costs little.** Each metric is measured on AC power, median of 5 runs:

   | Concurrency | Metric | Limit vs in-process engine (same lengths) |
   |---|---|---|
   | C=1 | TPOT | ≤ +3% |
   | C=1 | TTFT | ≤ +5 ms |
   | C=64 | output throughput | ≥ 95% |

6. **Nothing breaks.** The full test suite is green, and peak VRAM is reported (it must not grow:
   the API process uses no GPU memory).

## 7. Risks

- **Spawn startup time.** Model load plus CUDA graph capture takes seconds in the child process.
  The tests use a module-scoped server fixture.
- **XGrammar built-in `qwen_3` tag versus our template's thinking prompt.** See 4.4.
- **The C=64 throughput target may need batching of output messages and SSE writes.** vLLM batches
  per step; we will too.
- **Test-suite time grows** (server start per test module). We use the 0.6B model and one shared
  server per module.

## 8. Change log

- 2026-12-23: plan approved. Installed fastapi 0.168.4, uvicorn 0.58.0, uvloop 0.24.0,
  pyzmq 27.3.0, msgspec 0.23.0 (runtime) and openai 3.76.1 (dev). Side packages pulled in:
  starlette 1.11.2, opentelemetry-api 1.46.2 (by fastapi), jiter 0.21.0, sniffio 1.3.1 (by openai).
  torch and every other existing pin unchanged.
- Sub-step 1 (engine core process and IPC):
  - `LLMEngine.abort` / `Scheduler.abort`, an id -> request map, `last_sampled`, and
    `detokenize=False` (the tokenizer is kept for XGrammar only). `Request.num_cached_tokens` is set
    at the first admission (usage reporting).
  - `qengine/engine/core_messages.py` (msgspec structs), `core.py` (EngineCore logic +
    `run_engine_core`: busy loop, input/output threads, parent-pid watchdog), `core_client.py`
    (`AsyncEngineClient`).
  - Deviation, for a light API process: `TokenLogprob` moved to `qengine/sampling/outputs.py`
    (re-exported from `logprobs.py`), and `qengine.sampling.Sampler` is imported lazily. Importing
    the client side takes 0.04 s and loads no torch, Triton or FlashInfer.
  - Bug found while testing: zmq PUSH sends wait forever when no peer is connected, so
    `shutdown()` after a failed start hung. Sends are now non-blocking (SNDHWM=0, so `zmq.Again`
    means "no peer") through a synchronous shadow socket: `zmq.asyncio` puts `zmq.Again` inside the
    returned future instead of raising it (checked). Every wait in the tests now has a deadline.
  - `benchmarks/ipc_bench.py`: msgspec is 4-9x faster than pickle. One step's message for 64
    requests: 2.3 µs encode, 6.6 µs decode. Round trip between processes: 50 µs (R=1) to 131 µs
    (R=64 with 5 logprobs).
- Sub-step 2 (AsyncLLM):
  - `qengine/engine/async_llm.py`: `AsyncLLM.generate()` (async generator of `RequestOutput`
    deltas), one output-loop task, per-request `_Seq` with the phase 4 `IncrementalDetokenizer`;
    a stop string finishes the request here and sends `AbortRequests` to the engine core. If the
    consumer falls behind, the deltas that piled up are merged into one (fewer SSE events under
    load, as vLLM's RequestOutputCollector does). `n > 1` fans out to `<id>-<i>` with seed + i.
    Cancellation: the generator's `finally` aborts all unfinished sub-requests.
  - `Qwen3Tokenizer.token_bytes(id)`: raw bytes of a token (GPT-2 byte table inverted; added
    tokens as literal text), for the OpenAI logprobs `bytes` field. All 151,669 ids decode.
  - Tests (8): streamed text/ids/finish/stop reasons/logprobs equal to the offline engine for 31
    concurrent requests, including 16 stop-string cases (cut and include); stop string aborts
    the engine request; n = 3 seeded samples equal individual runs with seed + i; merged deltas
    for a slow consumer; cancelled tasks and closed generators free their blocks; rejected
    requests; engine death fails open streams. 6 of 6 mutants caught.
- Sub-step 3 (HTTP server):
  - `qengine/server/protocol.py` (pydantic request models, `to_sampling_params`),
    `qengine/server/api_server.py` (FastAPI app: `/health`, `/v1/models`, `/metrics` gauges,
    `/v1/completions`, `/v1/chat/completions`, SSE streaming, OpenAI error format, 400 instead of
    FastAPI's 422), `scripts/serve.py` (uvicorn + uvloop, h11 parser).
  - Defaults from `generation_config.json` for parameters the request leaves out. `max_tokens`
    left out means "until the context is full" (OpenAI semantics).
  - New engine behaviour: `LLMEngine.fit_max_model_len`. Without `--max-model-len` the limit is
    lowered to what the KV pool holds (Qwen3's 40,960 does not fit in 8 GB); an explicit value
    that does not fit stops the start-up, as in vLLM.
  - Disconnects: streaming responses are cancelled by Starlette when a write fails or the client
    goes away. Non-streaming requests race the handler against an `http.disconnect` listener
    (vLLM's `with_cancellation`).
  - Ctrl+C: SIGINT reaches the whole process group. The engine core now ignores SIGINT (the API
    process sends Shutdown) and exits quietly on SIGTERM, so a Ctrl+C no longer prints a
    KeyboardInterrupt traceback from the child.
  - Correction to section 4.3: openai 3.76.1 depends on `httpx2` (an httpx fork), not `httpx`.
    The tests use `httpx2` (already installed with openai); no new package.
  - Tests (11), against a real server process with the official client:
    - 16 concurrent chats identical to the offline engine (success criterion 2);
    - stream == non-stream; completions with text and token prompts; logprobs (values, bytes);
      defaults from generation_config; n = 3 and usage; stop strings; JSON schema and
      json_object;
    - 13 error cases in the OpenAI format;
    - 32 streams disconnected mid-generation: every KV block back within 1 s (success
      criterion 3); a non-streaming request abandoned by its client is aborted.
    - 6 of 6 mutants caught. The 6th (usage of n > 1 samples) survived at first; a test was
      added for it.
- Fix after sub-step 3: the full suite run after the sub-step 3 commit (72dba11) had 2 failures, and
  the commit was made anyway. That was my error: the command chained the commit after `tail`, so
  it never checked the result. Both failures were tests that expected "KV pool" errors, which
  `fit_max_model_len` now turns into max_model_len errors. Looking for other requests the engine
  core can reject exposed a real bug: XGrammar raises RuntimeError for an invalid regex, JSON
  schema or EBNF, and `EngineCore.handle` caught only ValueError. One such request killed the
  engine core, i.e. the server for every user. The fix:
  - `GrammarBackend.matcher` raises ValueError("invalid regex: ...") (HTTP 400);
  - `EngineCore.handle` reports any exception from `add_request` to that request only.
  Tests now send invalid grammars at all three levels (engine core, AsyncLLM, HTTP). Full suite:
  441 passed.
- Sub-step 4 (Qwen3 reasoning parser), decisions and findings:
  - Field name: vLLM renamed `reasoning_content` to `reasoning` (vLLM reasoning_outputs docs,
    v0.18.1 onwards); the roadmap names `reasoning_content`. We send both, with the same value,
    so clients written for either name work.
  - The parser works on detokenized text but switches to content only after the `</think>`
    token id (151668) was generated: a "</think>" spelled with smaller tokens in the answer does
    not end the reasoning. Known limitation, shared with vLLM: a hand-built "</think>" inside
    the reasoning followed later by the real token splits at the hand-built one.
  - `prompt_reasoning_state` reads the last turn of the prompt: "closed" (enable_thinking=False
    pre-fills an empty think block), "open" (the model will write `<think>`), "inside" (the
    prompt itself opened it).
  - Structured output with thinking on: the response format is wrapped in an XGrammar
    structural tag `<think>` any_text `</think>` "\n\n" FORMAT, so the model reasons freely
    and the grammar applies only to the answer.
  - Finding: a structural tag's own json_schema format allows any whitespace, and Qwen3-0.6B at
    T=0.6 fell into a "\n  \t\t\t" loop until max_tokens (1 of 4 seeds). The engine core now
    compiles every json_schema inside a tag to the compact-layout grammar that plain
    json_schema requests use (any_whitespace=False). After the fix all 4 seeds end with eos in
    313-353 tokens (were 466-2000). Compile errors are named after the inner format
    ("invalid regex: ..."), not "structural tag".
  - Finding: the failure tests that start their own engine core ran out of VRAM when run after
    the server, reasoning and structured modules (three engines alive at once on 8 GB), and a
    failed start then left the pytest process hanging at exit. Fixes: those 4 tests moved to
    `tests/test_engine_failures.py` (no shared engine in that module); the client sockets use
    ZMQ LINGER 0, so closing never waits for a dead peer.
  - Mutants (4/4 caught): schema not wrapped in the reasoning tag; flexible-whitespace JSON in
    tags; empty-string content instead of null when only reasoning was produced; no
    `reasoning_content` alias. Full suite: 456 passed.
- Sub-step 5 (tool calling), decisions and findings:
  - The risk of section 4.4 was real: XGrammar's built-in `qwen_3` tag with reasoning on starts
    the think block with begin "" and excludes "<think>", so it rejected outputs where the model
    writes "<think>" itself (verified with a matcher). Also, `import xgrammar` takes 1.25 s and
    loads torch in the API process. So `qengine/server/tools.py` builds the tag itself: the tool
    part is identical to the built-in one (a test compares them for auto, required, required
    without parallel calls and named tools), and the think part is reasoning_structural_tag.
  - Every request with tools is grammar-constrained ("auto" too: free text, but any
    "<tool_call>" must continue as a valid call). tool_choice "none" shows no tools to the model.
    tools together with response_format / structured_outputs are refused (400): two grammars for
    one answer are not combined.
  - The parser keys on the text "<tool_call>", the same rule the grammar trigger uses. Streaming:
    first piece of a call = id + name, then argument text; the tail that may start
    `}\n</tool_call>` is held back. Whitespace next to call blocks is dropped. A call cut off by
    max_tokens is reported with partial arguments and finish_reason "length"; otherwise
    finish_reason is "tool_calls" when calls were made.
  - Found and fixed: the parser dropped held-back whitespace before a call ("Let " + "me" became
    "Letme"), caught by character-level chunking.
  - Found and fixed, a phase 3 bug: the decode CUDA graph's page-index buffer was sized
    num_blocks + 1 + B, assuming each block appears once in a batch. With prefix caching a
    shared block appears in every table that uses it; n=4 fan-out under load overflowed it
    (332 vs 588) and killed the engine core. Now B x min(ceil(max_model_len / block_size),
    num_blocks), the same bound as vLLM's block table; regression test in test_batch_graphs.py.
  - Criterion 4: 36 requests x n=4 at T=1.0 (top_p 1, top_k 0), required and named tools,
    thinking on and off: 176 tool calls, all parse and validate (pydantic, extra="forbid").
  - Mutants (9/9 caught): required without at_least_one; parallel_tool_calls ignored; no
    hold-back of the closing tag; the whitespace bug; tools not shown to the model; finish_reason
    left as "stop"; tool_choice "none" still enforced; no thinking before calls; old graph
    buffer size.
- Sub-step 6 (metrics, load benchmark, phase end):
  - `/metrics` gained hand-written TTFT / ITL / E2E histograms and token / finish counters,
    measured in the API process (AsyncLLM output loop). The ITL buckets get extra edges below
    10 ms, since vLLM's first ITL edge (10 ms) would not resolve one decode step of this engine.
  - `benchmarks/serve_bench.py` (closed loop and Poisson, vLLM definitions). Finding: the first
    HTTP measurement showed TTFT 69 ms vs 31.5 ms in-process. The server-side histogram showed
    the engine part was normal, and a probe without the stop string gave 12 ms of overhead-free
    TTFT. The cause was the stop-string hold-back (len(stop) - 1 characters, phase 4), not the
    API layer; the in-process benchmark stamps tokens, not text. The overhead comparison
    therefore uses no stop string (`--no-stop` added to serving_bench.py), and the stop string
    effect is reported separately.
  - Criterion 5 is met (interleaved A/B): +0.6% TPOT, +0.85 ms TTFT at C=1, 99.8% throughput at
    C=64. No nsys look was needed.
