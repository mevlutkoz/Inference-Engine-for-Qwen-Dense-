# qwen3-1.7b: inference engine for Qwen3 (classic attention)

This is the **first engine** in this repository. Read `../CLAUDE.md` (shared rules) first; everything there applies here.

The engine targets the Qwen3 dense family, which uses **classic softmax attention with GQA**. Engines for newer attention designs (for example the Gated DeltaNet hybrid of Qwen3.5/3.6) will be built later in separate folders.

---

## 1. Decisions (approved by the user; ask before changing)

| Topic | Decision | Why |
|---|---|---|
| Main model | **Qwen3-1.7B** | ~3.4 GB in bf16, fits easily in 8 GB, leaves ~3 GB for the KV cache |
| Development/test model | **Qwen3-0.6B** | Loads fast, tests run quickly; same tokenizer (also the draft model for speculative decoding) |
| Quantization target | **Qwen3-4B-Instruct-2507** (FP8/NVFP4) | Does not fit in bf16; becomes usable once quantized |
| Stack | **Python + PyTorch**, **Triton** and, where needed, **CUDA** for hot paths | Same approach as vLLM and SGLang |
| Attention kernels | **FlashInfer** (paged KV, decode, sampling) | Supports sm_120; default backend of vLLM and SGLang |
| Use case | **Both single-user latency and concurrent requests** | Single-user speed first, throughput second |
| Correctness reference | **HF `transformers`** | All correctness tests compare against it |
| Python package name | `qengine` | Short and neutral |

**Never hardcode model architecture values** (layer count, head counts, head_dim, rope_theta, tie_word_embeddings...). Always read them from the model's `config.json`.

### Model weights

All weights live in this folder under `models/` (git-ignored). Download with the Hugging Face CLI, for example:

```
models/Qwen3-0.6B/
models/Qwen3-1.7B/
models/Qwen3-4B-Instruct-2507/        (phase 6)
models/Qwen3-4B-Instruct-2507-FP8/    (phase 6, if an official FP8 checkpoint exists)
```

Check the exact repository names on Hugging Face before downloading.

---

## 2. Target project layout

```
qwen3-1.7b/
├── CLAUDE.md
├── .venv/                  (git-ignored)
├── models/                 (git-ignored)
├── pyproject.toml
├── requirements.lock
├── qengine/
│   ├── config.py           ← model config + engine settings
│   ├── model/
│   │   ├── loader.py       ← safetensors → parameters
│   │   ├── qwen3.py        ← model architecture
│   │   └── layers/         ← rmsnorm, rope, attention, mlp, linear, embedding
│   ├── kernels/            ← our own Triton/CUDA kernels
│   ├── cache/              ← KV cache, block manager, prefix cache
│   ├── engine/             ← scheduler, model runner, sequence, engine loop
│   ├── sampling/           ← sampler, logits processors, structured output
│   ├── tokenizer/          ← tokenizer, chat template, incremental detokenizer
│   ├── spec_decode/        ← speculative decoding
│   ├── quant/              ← FP8 / NVFP4
│   └── server/             ← OpenAI-compatible API
├── tests/
├── benchmarks/
├── scripts/
└── docs/
    ├── phase-N-plan.md
    ├── phase-N.md
    ├── BENCHMARKS.md
    └── glossary.md
```

This is a target. Change it if needed, but explain the change.

---

## 3. Roadmap

Each phase lists a goal, the minimum scope, and the success criteria. Expand the scope in the planning step at the start of each phase.

### Phase 0: Environment, measurements and baseline

**Goal:** A working environment, the real limits of the hardware, and a baseline speed we have to beat.

**Scope:**
- Make sure the repository root has a git repo and a `.gitignore` that covers `models/`, `.venv/`, caches and profiler dumps (create them if missing). Create the `qwen3-1.7b` venv with `uv` (Python 3.12) and a `pyproject.toml`.
- Check the driver and CUDA version with `nvidia-smi`. Install the matching PyTorch and verify sm_120.
- Install Triton and FlashInfer. For each one, write a small test proving it runs on this GPU. (FlashInfer JIT compilation may need `nvcc`. If so, consider pip-installable options before a system CUDA toolkit; ask before anything that needs sudo.)
- Download Qwen3-0.6B and Qwen3-1.7B into `models/`.
- **Bandwidth benchmark:** measure the real GPU memory bandwidth (GB/s) with large tensor copies. This number is the roofline reference for the whole project.
- **Theoretical ceiling:** using the measured bandwidth, compute the batch-size-1 decode ceiling for each model (`bandwidth / weight bytes`). Walk the user through this calculation step by step.
- **HF baseline:** run Qwen3-1.7B with `transformers`, generate a short chat answer, and measure batch-size-1 decode speed (tokens/s), TTFT and memory use. This is our baseline.
- Start `docs/glossary.md` with: prefill, decode, memory-bound, compute-bound, roofline, TTFT, TPOT.

**Success criteria:** All libraries tested on the GPU. Bandwidth measured. HF baseline speed and the theoretical ceiling recorded in `docs/BENCHMARKS.md`.

### Phase 1: Reference model (the correctness foundation)

**Goal:** Write Qwen3 from scratch in plain PyTorch and prove it produces **the same** results as HF. Every later optimization is tested against it.

**Scope:**
- `config.json` reader.
- safetensors weight loader (mmap, straight to GPU, name mapping).
- Layers, each one separate and readable: embedding, RMSNorm, RoPE, **QK-Norm**, GQA attention (plain `softmax(QK^T)V` first, no cache), SwiGLU MLP, LM head (with `tie_word_embeddings` support).
- Tokenizer (HF `tokenizers`) + chat template (including Qwen3's `enable_thinking` option).
- A simple greedy generation loop without a cache.
- **Tests:**
  - A layer-by-layer activation comparison tool (compare every layer's output with HF, report the max difference).
  - Final logits match HF within tolerance (a tolerance suited to bf16, and a very tight one in fp32 mode).
  - The first 50 greedy tokens are identical to HF.
- Walk the user through every part of the Transformer decoder in the code (explain RoPE and GQA especially intuitively).

**Success criteria:** Layer-by-layer and logit tests pass. Greedy output matches HF. (Speed does not matter in this phase; explain why it is slow.)

### Phase 2: Single-user speed

**Goal:** Batch-size-1 decode speed above **90% of the theoretical ceiling** computed in phase 0. (Raised from 85% after phase 0: HF static cache + torch.compile already reaches 85.7%.)

**Scope (each item is its own sub-step, measured before and after):**
1. **KV cache** (simple, contiguous first): split the prefill and decode paths. Show the speed difference.
2. **Static memory:** no new allocations during decode (preallocated buffers).
3. **Weight fusion:** one QKV matrix, one gate+up matrix.
4. **FlashInfer attention** for prefill and decode, with a correctness comparison against our simple attention.
5. **Fused kernels:** RMSNorm + residual add, QK-Norm + RoPE, SiLU×mul. Try `torch.compile` first and measure, then **write at least one of them in Triton ourselves** (for learning). Compare the two.
6. **CUDA Graphs:** capture the decode step. **Show** why CPU overhead matters with an Nsight Systems profile (before/after timeline).
7. **Profiling:** a per-kernel breakdown of one decode step with `nsys`. Show where the time goes in a table.

**Success criteria:** Batch-size-1 decode ≥ 90% of the ceiling. Correctness tests still pass. The contribution of every optimization is recorded as a table in `docs/BENCHMARKS.md`.

### Phase 3: Many requests (paged KV + scheduler)

**Goal:** Serve several requests at the same time while using memory efficiently.

**Scope:**
- **Paged KV cache:** block-based memory (choose the block size among the values FlashInfer supports and justify it), block tables, slot mapping.
- **Block manager:** allocation, freeing, reference counting.
- **Prefix caching:** chained hashing or a radix tree (compare both, pick one). Freed blocks keep their content until reused (LRU eviction).
- **Scheduler:** continuous batching. **Chunked prefill with prefill and decode mixed in the same step** (no "decode waits while prefill runs" limitation). Token budget. Preemption (recompute).
- **Model runner:** ragged/varlen batch preparation, FlashInfer paged prefill/decode wrappers, CUDA graphs for several batch sizes (with padding).
- **Tests:**
  - The same prompts run one by one and all together must produce **identical** greedy outputs.
  - Prefix cache hit rate test.
  - A stress test showing preemption works correctly when memory runs out.
- Benchmark: throughput and ITL at 1, 4, 16 and 64 concurrent requests.

**Success criteria:** Concurrent requests are correct. Throughput grows with concurrency (shown as a table). Prefix caching clearly lowers TTFT for shared prefixes.

### Phase 4: Sampling and structured output

**Goal:** Full control over generation.

**Scope:**
- Greedy, temperature, top-k, top-p, min-p (different parameters per request inside one batch).
- Repetition, presence and frequency penalties.
- Seeded, reproducible sampling.
- Stop tokens and **stop strings** (must work when a string is split across tokens).
- Logprobs (with top-N alternatives).
- FlashInfer sampling kernels where possible (sort-free top-k/top-p). Explain why they are faster.
- **Structured output:** JSON schema and regex constraints with XGrammar; overlap grammar mask computation with the GPU forward pass.
- **Incremental detokenization:** correct handling of partial UTF-8 characters for streaming (test with Turkish characters).

**Success criteria:** Every sampling parameter has a test. Output generated under a JSON schema is always valid. The latency added by sampling is measured and small.

### Phase 5: API server

**Goal:** Turn the engine into a service real applications can use.

**Scope:**
- OpenAI-compatible endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`.
- SSE streaming.
- Request cancellation when the client disconnects (KV blocks must be freed).
- **Process split:** the API server (asyncio) and the GPU engine loop run in separate processes connected by ZeroMQ or similar fast IPC. Explain why we split them (GIL, latency).
- Qwen3-specific: thinking mode (`enable_thinking`), parsing `<think>` content into `reasoning_content`, tool calling (`<tool_call>` parsing).
- End-to-end tests with the official `openai` Python client.
- Benchmark: TTFT, ITL and throughput under a realistic load (a tool similar to the vLLM/SGLang benchmark scripts).
- A simple `/metrics` endpoint (running requests, KV usage, tokens/s).

**Success criteria:** Streaming chat and tool calling work through the `openai` client. Cancellation frees memory. The latency added by the API layer is measured.

### Phase 6: Quantization

**Goal:** Less memory, faster decode, and running Qwen3-4B-Instruct-2507.

**Scope:**
- **FP8 weights:** Qwen's official FP8 checkpoints (if they exist) and their format (block-wise scales). An FP8 GEMM path: pick by measurement among FlashInfer / CUTLASS / `torch._scaled_mm`, whichever runs on this GPU and is fastest.
- **NVFP4 weights:** Blackwell's 4-bit format. A ready-made checkpoint or our own quantization (evaluate tools such as NVIDIA ModelOpt or llm-compressor). Find and verify a GEMM kernel that supports it on this GPU.
- **FP8 KV cache.**
- **Accuracy evaluation:** perplexity difference vs bf16 on a small dataset, plus a comparison on a few simple tasks. Show the quality loss as numbers.
- Explain again, using the roofline, why quantization speeds up decode.

**Success criteria:** Qwen3-4B-Instruct-2507 runs in 8 GB. Speed above 80% of its ceiling. Quality loss measured and reported.

### Phase 7: Speculative decoding

**Goal:** Push single-user decode speed beyond the memory-bound limit.

**Scope:**
- Theory first: why it works, and the relationship between acceptance rate and speedup (with a simple formula).
- **Draft model:** Qwen3-0.6B → Qwen3-1.7B.
- **N-gram / prompt lookup decoding** (no draft model; strong for code and summarization).
- **EAGLE-3:** integrate a ready-made EAGLE-3 head for the target model if one exists; otherwise explain why not.
- **Rejection sampling**, with tests showing the output distribution is unchanged (identical output for greedy, a statistical test for sampling).
- Integration with the paged KV cache (reclaiming slots of rejected tokens). A CUDA graph for the verification step.
- Benchmark: acceptance rate and speedup on different task types (chat, code, summarization).

**Success criteria:** Output correctness is preserved. At least one method gives a measurable batch-size-1 speedup. A table shows which method wins in which situation.

### After phase 7

This engine is complete. When phase 7 is done, give the user a short Turkish summary of what a hybrid-attention engine (Qwen3.5/3.6: Gated DeltaNet + gated attention) will need on top of this one: recurrent state management, `flash-linear-attention` kernels, state checkpointing for prefix caching, and state rollback for speculative decoding. That engine will be built in a new folder.
