# Benchmarks

All numbers are measured on this machine; raw results live in `benchmarks/results/`.
Rules: warmup, `torch.cuda.synchronize()` / CUDA events, >= 5 repetitions, median.

Hardware: RTX 5070 Laptop (sm_120, 8 GB, 128-bit GDDR7), driver 595.99.02.
Software: torch 2.15.0+cu132, triton 3.9.0, flashinfer 0.7.7, transformers 5.27.0, Python 3.12.16.

---

## Phase 0 (2026-12-10): bandwidth, ceiling, HF baseline

Power profile: **balanced** (GPU power limit varied 78-95 W during runs; recorded per file).

### Memory bandwidth (`benchmarks/bandwidth.py`, 20 reps, median, fp32 buffers)

Datasheet peak: 128 bit x 12001 MHz x 2 = **384.0 GB/s**.

| Size | copy (read+write, counts 2N) | torch `sum` (read) | own Triton read kernel |
|---|---|---|---|
| 256 MB | 318.4 GB/s (82.9%) | 343.2 GB/s (89.4%) | 343.3 GB/s (89.4%) |
| 512 MB | 318.8 GB/s (83.0%) | 368.1 GB/s (95.8%) | 368.2 GB/s (95.9%) |
| 1 GB | 339.6 GB/s (88.4%) | 369.7 GB/s (96.3%) | 369.6 GB/s (96.2%) |
| 2 GB | 337.9 GB/s (88.0%) | 370.1 GB/s (96.4%) | 370.2 GB/s (96.4%) |

**Roofline for the project: 370.2 GB/s** (best read-only median, 96.4% of datasheet).
Spread between repetitions < 2% except one 512 MB copy run (17%). GPU 47 C -> 55 C during the run,
memory clock 12001 MHz at the end (no throttling seen).

### Batch-size-1 decode ceiling (`benchmarks/ceiling.py`)

Bytes read per token = all layer weights + full LM head (tied, read once) + one embedding row
+ KV cache of the context (112 KiB per context token for both models).

| Model | Weights read / token | Ceiling ctx 0 | ctx 1024 | ctx 4096 |
|---|---|---|---|---|
| Qwen3-0.6B | 1.192 GB | 310.5 tok/s (3.22 ms) | 282.7 tok/s | 222.8 tok/s |
| Qwen3-1.7B | 3.441 GB | **107.6 tok/s (9.30 ms)** | 104.0 tok/s | 94.7 tok/s |

Files on disk are larger (0.6B: 1.503 GB, 1.7B: 4.063 GB) because `lm_head.weight` is stored as an
exact copy of `embed_tokens.weight`.

### HF transformers baseline, Qwen3-1.7B (`benchmarks/hf_baseline.py`)

bf16, SDPA, greedy, batch size 1, chat template (thinking off), prompt 23 tokens, 128 new tokens
(forced with `min_new_tokens`), 3 warmups, 5 reps, median. Ceiling at the average decode context (87).

| Mode | TTFT | TPOT | Decode | % of ceiling (107.3 tok/s) | Peak VRAM |
|---|---|---|---|---|---|
| default (dynamic cache) | 15.14 ms | 14.43 ms | **69.3 tok/s** | 64.6% | 3.49 GB |
| static cache + torch.compile | 19.09 ms | 10.88 ms | **91.9 tok/s** | 85.7% | 3.51 GB |

Weights in VRAM: 3.44 GB (HF also shares the tied matrix). Compile verified: first call 15.1 s,
next 0.2 s, 1 Dynamo graph.
