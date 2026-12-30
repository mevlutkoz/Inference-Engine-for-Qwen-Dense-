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

---

## Phase 1 (2026-12-15): reference model, cache-less greedy loop

Power profile: **balanced**. Raw: `benchmarks/results/naive_generate.json` (`benchmarks/naive_generate.py`).

Qwen3-1.7B, bf16, our plain PyTorch model, batch size 1, **no KV cache** (each step = full forward
over the whole context, LM head on the last position only). One step timed with CUDA events,
3 warmups, 7 reps, median. Ceiling 107.6 tok/s (phase 0, context 0).

| Context | ms / step | tok/s | % of ceiling |
|---|---|---|---|
| 1 | 16.17 | 61.85 | 57.5% |
| 20 | 16.27 | 61.47 | 57.1% |
| 100 | 20.25 | 49.39 | 45.9% |
| 500 | 75.71 | 13.21 | 12.3% |
| 1000 | 191.60 | 5.22 | 4.9% |
| 2000 | 509.74 | 1.96 | 1.8% |

Peak VRAM 3.85 GiB (weights 3.205 GiB + activations at context 2000). Load: 310 tensors, 3.44 GB,
0.3 s with a warm page cache; load-time peak = weights + 0.06 GiB.

Correctness (no speed): bit-identical to HF eager for per-layer outputs and logits (0.6B fp32,
1.7B bf16, 1 / 26 / 1000 tokens) and for 50 greedy tokens vs HF without cache; vs HF with cache,
two proven near-ties. Details in `docs/phase-1.md`.

---

## Phase 2 (started 2026-12-15): single-user speed, step by step

Protocol = phase 0 HF baseline (`benchmarks/engine_bench.py`): 23-token chat prompt (thinking
off), 128 new tokens (EOS ignored), 3 warmups, 5 reps, median; ceiling at the average decode
context (107.3 tok/s). `--long`: 972-token prompt, ceiling 104.0 tok/s. Power profile: balanced.
Target: >= 96.6 tok/s (90%).

| Sub-step | TTFT | TPOT | Decode tok/s | % of ceiling | TPOT, 972-tok prompt | Peak VRAM |
|---|---|---|---|---|---|---|
| Phase 1 (no cache), from `naive_generate.json` | - | ~16-17 ms (ctx ~87) | ~60 | ~56% | 191.6 ms (ctx 1000) | 3.85 GiB |
| 1. KV cache (contiguous, 448 MiB) | 16.12 ms | 15.21 ms | 65.8 | 61.3% | 15.44 ms (64.8 tok/s, 62.3%) | 3.68 / 3.80 GiB |
| 2. Static memory (RoPE table, token stays on GPU, copy-free GQA, no decode mask) | 16.72 ms | 14.15 ms | 70.7 | 65.9% | 14.26 ms (70.1 tok/s, 67.4%) | 3.68 / 3.80 GiB |
| 3. Fused qkv_proj + gate_up_proj (single run) | 16.70 ms | 14.46 ms | 69.2 | 64.5% | 14.11 ms (70.9 tok/s, 68.1%) | 3.68 / 3.80 GiB |
| 4. FlashInfer attention (prefill + decode) | 12.56 ms | 11.75 ms | 85.1 | 79.4% | 12.02 ms (83.2 tok/s, 80.0%) | 3.68 / 3.73 GiB |
| 5a. Triton fused residual-add + RMSNorm | 11.99 ms | 11.23 ms | 89.0 | 83.0% | 11.79 ms (84.8 tok/s, 81.6%) | 3.68 / 3.73 GiB |
| 5b. Triton QK-Norm + RoPE and SiLU x mul | 10.77 ms | 10.06 ms | **99.4** | **92.6%** | 10.38 ms (96.4 tok/s, 92.7%) | 3.68 / 3.71 GiB |
| 6. CUDA graph decode (+ K/V write fused into the QK kernel) | 10.74 ms | 9.94 ms | **100.6** | **93.8%** | 10.21 ms (97.9 tok/s, 94.1%) | 3.81 / 3.84 GiB |

**Run-to-run noise.** Separate runs of the same code differ by up to ~0.3 ms TPOT (GPU clock and
temperature). Sub-step 3's single run looked *slower* than sub-step 2 (14.46 vs 14.15 ms); an
interleaved A/B in the same session (`--disable fuse_weights`, 2 rounds) shows the real effect:
fused **13.57 / 13.83 ms** vs unfused **14.03 / 14.38 ms**, i.e. **-0.5 ms (-3.6%)**. From now on
each sub-step's contribution is measured with interleaved A/B runs.

**GEMV efficiency at bs=1** (one bf16 matrix-vector product, 28 distinct weights so reads come
from VRAM, 20 reps, median; roofline 370.2 GB/s):

| Shape (rows x cols) | Time | Achieved | % of roofline |
|---|---|---|---|
| q 2048 x 2048 | 26.1 us | 321.6 GB/s | 87% |
| k / v 1024 x 2048 | 14.3 us | 293.8 GB/s | 79% |
| **qkv fused 4096 x 2048** | 50.6 us | 331.6 GB/s | 90% |
| o 2048 x 2048 | 24.7 us | 339.4 GB/s | 92% |
| gate / up 6144 x 2048 | 70.4 us | 357.3 GB/s | 97% |
| **gate_up fused 12288 x 2048** | 138.8 us | 362.7 GB/s | 98% |
| down 2048 x 6144 | 74.7 us | 337.0 GB/s | 91% |

Fusing helps small matrices most (k/v reach only 79%). The weight GEMVs are already near the
roofline: the remaining gap to the ceiling (13.7 ms step vs 9.3 ms of weight reads) is small ops
and kernel launches, the target of sub-steps 5 and 6.

**Sub-step 4 A/B** (`--attention flashinfer|torch`, interleaved, 2 rounds each):

| Prompt | FlashInfer TTFT / TPOT | torch TTFT / TPOT | Gain |
|---|---|---|---|
| 23 tokens | 12.60 / 11.70, 12.65 / 11.71 ms | 16.39 / 13.91, 16.07 / 14.00 ms | TPOT -2.25 ms (-16%), TTFT -3.6 ms |
| 972 tokens | 104.82 / 12.01, 100.63 / 12.00 ms | 145.11 / 13.82, 149.45 / 13.53 ms | TPOT -1.67 ms, TTFT -44 ms (-30%) |

The decode gain at short context is mostly *fewer kernels* (1 FlashInfer kernel per layer instead
of ~8 torch ops with their allocations), not attention math: at ctx ~87 the KV read is only ~10 MB.

**Sub-step 5a A/B** (`--norm triton|torch`, interleaved, 2 rounds each, on AC power):

| Prompt | Triton TTFT / TPOT | torch TTFT / TPOT | Gain |
|---|---|---|---|
| 23 tokens | 11.97 / 11.22, 12.01 / 11.30 ms | 12.54 / 11.97, 12.73 / 12.19 ms | TPOT -0.8 ms (-7%), TTFT -0.6 ms |
| 972 tokens | 97.92 / 11.40, 98.02 / 11.40 ms | 101.11 / 11.93, 100.43 / 11.90 ms | TPOT -0.5 ms, TTFT -2.8 ms |

56 add+norm calls per step x ~9 eager kernels -> 56 kernels: ~450 fewer launches per decode step.
The standard long-prompt run (11.79 ms) was taken later than the A/B pairs; the ~0.4 ms gap is
run-to-run drift (see the noise note above), which is why contributions come from A/B pairs.
Note: an earlier A/B attempt on 2026-12-16 ran on battery (14-15 ms TPOT); discarded.

**Sub-step 5b A/B** (`--set qk_norm_rope_backend=torch act_backend=torch` vs default, 2 rounds, AC):

| | Triton QK-Norm+RoPE + SiLU x mul | torch for both | Gain |
|---|---|---|---|
| TTFT / TPOT (23-token prompt) | 10.80 / 10.06, 10.87 / 10.08 ms | 11.98 / 11.20, 11.94 / 11.21 ms | TPOT -1.14 ms (-10%), TTFT -1.1 ms |

Per layer ~28 eager kernels for QK-Norm+RoPE become 1, and 2 for SiLU x mul become 1: ~780 fewer
launches per decode step. The phase 2 target (>= 96.6 tok/s, 90%) is reached with eager launches;
sub-step 6 (CUDA graphs) attacks the remaining launch overhead.
Accuracy (972-token prompt, mean max-top-50 |bf16 - fp32| per position): phase 1 reference
0.265, engine 0.187.

**Sub-step 5c: fused-op comparison** (`benchmarks/fused_kernels_bench.py`, real inputs from every
layer of a 972-token 1.7B prefill; µs per call, median of 5; eager = Python launch loop,
graph = CUDA-graph replay = GPU time only; "HF-ideal mismatches" = outputs differing from an
fp64 result with HF's bf16 rounding points; steps vs eager at pair scale for QK-Norm + RoPE):

| Op | Implementation | T=1 eager | T=1 graph | T=972 eager | T=972 graph | HF-ideal mismatches | max steps vs eager |
|---|---|---|---|---|---|---|---|
| add + RMSNorm | eager torch | 33.36 | 7.57 | 116.3 | 100.4 | 655 (0.000588%) | 0 |
| add + RMSNorm | torch.compile | 14.03 | 1.29 | 13.66 | 9.39 | 29,825,661 (26.8%) | 2 |
| add + RMSNorm | our Triton | 10.13 | 1.17 | 10.08 | 8.35 | 582 (0.000522%) | 2 |
| add + RMSNorm | FlashInfer | 9.07 | 1.07 | 9.66 | 9.51 | 38,450,013 (34.5%) | 3 |
| SiLU x mul | eager torch | 8.07 | 2.05 | 156.12 | 155.93 | 0 (0%) | 0 |
| SiLU x mul | torch.compile | 12.88 | 0.85 | 55.68 | 74.72 | 46,020,573 (27.5%) | 1 |
| SiLU x mul | our Triton | 10.01 | 1.08 | 74.49 | 77.5 | 0 (0%) | 0 |
| SiLU x mul | FlashInfer | 5.91 | 0.83 | 71.0 | 73.37 | 46,020,558 (27.5%) | 1 |
| QK-Norm + RoPE | eager torch | 124.49 | 30.63 | 285.2 | 217.19 | 515 (0.000616%) | 0 |
| QK-Norm + RoPE | torch.compile | 17.07 | 2.67 | 16.42 | 12.5 | 34,861,375 (41.7%) | 3 |
| QK-Norm + RoPE | our Triton | 13.23 | 1.31 | 26.3 | 24.58 | 501 (0.000599%) | 2 |
| QK-Norm + RoPE | FlashInfer | 37.35 | 3.98 | 55.28 | 35.12 | 35,340,187 (42.3%) | 3 |

End-to-end (972-token prompt; mean over positions of max |bf16 - fp32| on the fp32 top-50; and
A/B TPOT, 2 rounds):

| Engine config | Mean error vs HF fp32 | TPOT |
|---|---|---|
| phase 1 reference (HF-identical) | 0.265 | |
| eager torch fused ops | 0.182 | 11.20 ms (5b A/B) |
| **our Triton kernels (default)** | 0.187 | 10.07 / 10.08 ms |
| FlashInfer norm + SiLU, Triton QK | 0.176 | 10.08 / 10.08 ms |

Reading: in a CUDA graph all fused implementations of add+norm and SiLU cost ~1 µs at decode;
eager launch cost is what differs (FlashInfer's C++ launch ~1-4 µs cheaper than a Triton launch
from Python), yet end-to-end TPOT is identical, i.e. the decode step is no longer launch-bound
in these ops. torch.compile and FlashInfer skip HF's intermediate bf16 roundings: 27-42% of
outputs move 1-3 steps off HF (slightly closer to fp32 end to end), which fails our HF-fidelity
kernel criterion. Our QK kernel is the fastest at decode (1.3 µs vs 2.7 torch.compile, 4.0
FlashInfer's two-kernel path) but 2x slower than torch.compile at T=972 (24.6 vs 12.5 µs:
one 1-warp program per token-head); x28 layers that is 0.34 ms of an ~85 ms TTFT.
Decision: defaults stay our Triton kernels (same speed, faithful to the HF reference);
FlashInfer remains selectable (`--set norm_backend=flashinfer act_backend=flashinfer`).

**Sub-step 6: CUDA graph decode.** Same engine, `--disable cuda_graph` = eager decode (both with
the K/V cache write fused into the QK-Norm+RoPE kernel). A/B, 2 rounds each, AC power:

| | graph | eager | gain |
|---|---|---|---|
| TPOT, plan() before each replay | 9.99 / 9.97 ms | 10.03 / 10.02 ms | -0.05 ms |
| TPOT, next plan() overlapped with the running replay (final) | 9.94 / 9.94 ms | 10.03 / 10.03 ms | **-0.09 ms (-0.9%)** |
| TPOT with all 32 CPU threads busy (single runs) | 10.15 ms | 10.25 ms | -0.10 ms |

Nsight Systems, median of 100 decode steps (`scripts/profile_decode.py`; nsys slows every CUDA
API call, so the eager wall time under the profiler is inflated; the host-clock rows are
without profiler):

| mode | wall | CPU enqueue | GPU busy | GPU idle | kernels/step |
|---|---|---|---|---|---|
| eager, under nsys | 13388 µs | 11699 µs | 9757 µs | 3630 µs | 257 |
| graph, under nsys | 10189 µs | 224 µs | 9852 µs | 337 µs | 287 |
| eager, no profiler | 10058 µs | 4518 µs | | | |
| graph, no profiler | 10039 µs | 82 µs | | | |

Why the graph gains so little here: after sub-steps 3-5 an eager step is only ~257 kernels; the
CPU enqueues them in ~4.5 ms while the GPU needs ~9.8 ms, so the CPU is always ahead and the GPU
never waits for a launch except at the start of a step. The 113 GEMVs alone take 9.54 ms (3.44 GB
at ~361 GB/s = 97.5% of the measured 370 GB/s roofline). The graph cuts CPU work per step 55x
(4.5 ms -> 0.08 ms), which matters once the host has other work (scheduler, API server: phases
3 and 5) or a slower CPU. Its GPU side is slightly heavier: FlashInfer's graph-capable paged
decode (4.7 µs at ctx 100 vs 3.8 µs single_decode; split-KV merge kernel at long context).
The first graph version wrote K/V with index_copy_ (2 kernels x 28 layers, ~2.4 µs each) and
was no faster than eager; fusing the cache write into the QK kernel removed them.

### Phase 2 result (2026-12-17): where one decode step's time goes

**Per-kernel breakdown of one graph decode step** (`scripts/profile_decode.py record` then
`kernels`; Nsight Systems with `--cuda-graph-trace=node`, 23-token prompt, decode steps 31-130,
median over 100 steps of the per-step sum per op; AC power). "Bytes read" = the weights the op
must stream from VRAM (computed from `config.json`); the roofline is the measured 370.2 GB/s.
Node-level graph tracing adds a little time to every kernel, so these times are slightly
pessimistic (GPU busy 9.89 ms here vs 9.94 ms TPOT for the whole step without the profiler).

| op | kernels/step | time/step (µs) | share | bytes read/step | GB/s | % roofline |
|---|---|---|---|---|---|---|
| gate_up_proj | 28 | 3845.8 | 38.9% | 1409.3 MB | 366 | 99.0% |
| down_proj | 28 | 2055.0 | 20.8% | 704.6 MB | 343 | 92.6% |
| lm_head | 1 | 1677.5 | 17.0% | 622.3 MB | 371 | 100.2% |
| qkv_proj | 28 | 1315.9 | 13.3% | 469.8 MB | 357 | 96.4% |
| o_proj | 28 | 678.4 | 6.9% | 234.9 MB | 346 | 93.5% |
| attention (FlashInfer paged decode) | 28 | 162.7 | 1.6% | | | |
| add_rmsnorm (ours, Triton) | 57 | 59.5 | 0.6% | | | |
| merge (FlashInfer split-KV merge) | 28 | 39.0 | 0.4% | | | |
| silu_mul (ours, Triton) | 28 | 26.2 | 0.3% | | | |
| qk_norm_rope + K/V write (ours, Triton) | 28 | 25.9 | 0.3% | | | |
| rope cos/sin gather | 3 | 5.6 | 0.1% | | | |
| argmax | 1 | 5.3 | 0.1% | | | |
| pos += 1 | 1 | 0.9 | 0.0% | | | |
| **all GEMVs** | 113 | 9572.6 | 96.7% | 3.441 GB | 359 | 97.1% |
| **total GPU busy** | 287 | 9894.7 | 100% | | | |

(lm_head at 100.2%: the roofline is a copy benchmark, a pure-read GEMV can match it; within noise.)

Reading the table:
- **97% of the step is reading weights.** Streaming 3.441 GB at 370.2 GB/s takes 9.30 ms at
  the very least; our GEMVs need 9.57 ms (97.1%). The ceiling of 107.3 tok/s = 9.32 ms/token.
- **Gap to the ceiling: 9.94 - 9.32 = 0.62 ms per token**, roughly: GEMVs below roofline
  ~0.27 ms (mostly down_proj and o_proj at 92-94%: their 2048 output rows give fewer, longer
  rows to cuBLAS's GEMV), the 170 small kernels 0.32 ms (attention alone 0.16 ms), and
  ~0.05-0.1 ms of GPU idle at step boundaries (host sync for the EOS check).
- Before phase 2 (phase 1, no cache) one step ran ~1680 kernels; now 287, of which 113 are
  GEMVs that cannot be removed at bf16 (only fewer bytes, phase 6, or fewer steps, phase 7,
  help).

**Contribution of every phase 2 sub-step** (23-token prompt, TPOT; "A/B" = interleaved runs in
one session, the reliable number; "sequential" = difference between the standard runs above,
which drift by up to ~0.3 ms):

| Sub-step | What changed | TPOT gain | Source | tok/s after | % of ceiling |
|---|---|---|---|---|---|
| 1. KV cache | compute only the new token, keep K/V | ~16-17 -> 15.21 ms (TTFT/TPOT split) | sequential | 65.8 | 61.3% |
| 2. Static memory | no per-step allocations, token stays on GPU, copy-free GQA | -1.06 ms | sequential | 70.7 | 65.9% |
| 3. Weight fusion | 1 qkv GEMV instead of 3, 1 gate_up instead of 2 | -0.5 ms (-3.6%) | A/B | 69.2 (drift) | 64.5% |
| 4. FlashInfer attention | fused decode/prefill attention kernels | -2.25 ms (-16%) | A/B | 85.1 | 79.4% |
| 5a. Triton add + RMSNorm | ~7 kernels -> 1, twice per layer | -0.8 ms (-7%) | A/B | 89.0 | 83.0% |
| 5b. Triton QK-Norm+RoPE, SiLU x mul | ~12 kernels -> 1, 2 -> 1 per layer | -1.14 ms (-10%) | A/B | 99.4 | 92.6% |
| 6. CUDA graph decode (+ fused K/V write) | one graph launch per step, CPU work 4.5 -> 0.08 ms | -0.09 ms (-0.9%) | A/B | **100.6** | **93.8%** |

Phase 2 target (>= 90% of the ceiling, >= 96.6 tok/s) is met: **100.6 tok/s = 93.8%** on the
23-token prompt, **97.9 tok/s = 94.1%** on the 972-token prompt, vs HF eager 69.3 tok/s and HF
static cache + torch.compile 91.9 tok/s (phase 0). Peak VRAM 3.81 GiB (weights 3.2 GiB + KV
cache 448 MiB + FlashInfer workspace 128 MiB).

## Phase 3 (started 2026-12-17): many requests

### Sub-step 1: page size and KV pool size

**Page size** (`benchmarks/page_size_bench.py`, FlashInfer 0.7.7 paged wrappers, blocks from a
shuffled pool, GPU time = median of 7 x 50 runs, plan = host time, median of 50; AC power):

| case | page 1 | page 16 | page 32 | page 64 |
|---|---|---|---|---|
| decode bs=1, ctx 1000 | 11.1 us | 11.2 us | 11.2 us | 11.3 us |
| decode bs=16, ctx 1000 | 197.3 us | 196.5 us | 196.5 us | 184.4 us |
| decode bs=64, ctx 500 | 363.3 us | 362.8 us | 359.8 us | 359.2 us |
| prefill bs=1, 512 new of 1024 | 118.2 us | 121.8 us | 120.0 us | 116.0 us |
| prefill bs=8, 128 new of 1024 | 261.2 us | 259.4 us | **407.3 us** | **413.1 us** |
| plan(), decode bs=64 | 54.6 us | 46.3 us | 46.3 us | 43.9 us |

Decode reads the KV at 333-371 GB/s with any page size (bandwidth-bound, the roofline is 370).
Chosen: **16** (no slowdown anywhere, small tables, at most 15 wasted positions per request).

**KV pool from the profile run** (`profile_num_blocks`, 90% of 7.53 GiB):

| token budget | weights | activations | non-torch | KV budget | blocks | positions |
|---|---|---|---|---|---|---|
| 512 | 3.21 GiB | 50 MiB | 238 MiB | 3.29 GiB | 1923 | 30,768 |
| 2048 | 3.21 GiB | 105 MiB | 238 MiB | 3.23 GiB | 1892 | 30,272 |

After allocating the 1892-block pool: 6.44 GiB allocated, 815 MiB of the device still free
(room for CUDA graphs, sub-step 5). Phase 2's contiguous cache held 4096 positions for ONE request.

### Sub-step 2: batched model runner (eager, no CUDA graphs yet)

`benchmarks/batch_decode_bench.py --label eager_runner`: B copies of the 29-token chat prompt,
128 decode steps, median of 5 after 2 warmups, AC power. Ceiling = B / ((3.44 GB + B x 93 x
112 KiB) / 370.2 GB/s).

| batch | step | throughput | % of ceiling | prefill + 1st token |
|---|---|---|---|---|
| 1 | 10.21 ms | 97.9 tok/s | 91.3% | 10.8 ms |
| 4 | 10.51 ms | 380.5 tok/s | 89.5% | 14.3 ms |
| 16 | 11.03 ms | 1450.6 tok/s | 88.5% | 45.9 ms |
| 64 | 13.30 ms | **4811.6 tok/s** | 83.7% | 155.6 ms |

Peak VRAM 4.68 GiB. 64 requests: the step is 30% longer than for one, but produces 64 tokens:
49x the bs=1 throughput (phase 3 target: >= 10x). bs=1 through the eager runner: 10.21 ms vs
10.03 ms for phase 2's eager decode (the runner's per-step host work: Python lists, two plans);
CUDA graphs come in sub-step 5.

### Sub-step 3: scheduler and engine loop

Same workload as sub-step 2 at 64 requests, but through `LLMEngine.generate` (scheduler +
runner), median of 5 after 2 warmups (scratch measurement, AC power):

| path | step | throughput |
|---|---|---|
| runner directly (sub-step 2) | 13.30 ms | 4812 tok/s |
| engine loop (scheduler + runner) | 13.21 ms | 4843 tok/s |

Scheduler host time (`schedule()` + `update()`) for one decode step of 64 requests: **52 us**,
0.4% of the step. Preemption stress test (8 requests, 80-block pool): 66 steps, 3 preemptions,
all preempted requests recomputed to identical outputs.

### Sub-step 4: prefix caching

`benchmarks/prefix_cache_bench.py`: the same ~1000-token document + a new question each time
(1030-token prompts), one request at a time, TTFT median of 7 after 3 warmups, AC power.

| prefix caching | TTFT | prompt tokens from the cache |
|---|---|---|
| off | 88.62 ms | 0 of 1030 |
| on | **12.39 ms** | 1006 of 1030 |

**7.2x lower TTFT** (phase 3 target: >= 3x). The remaining 12.4 ms is a 24-token prefill, which
costs about one weight read like a decode step. Engine test: 4 requests sharing a 953-token
prefix, requests 2-4 hit exactly 59 blocks each (2832 of 3882 looked-up tokens). Random scheduler
workloads (half of the prompts sharing a prefix): hit rate 24-33%, and preemptions drop from
44-72 to 21-27 per run because a preempted request finds its own blocks again.

### Sub-step 5: CUDA graphs for decode batches

`benchmarks/batch_decode_bench.py` (`--eager` for the A/B), 128 new tokens, median of 5,
AC power, interleaved rounds (eager, then graphs):

| batch | eager step | graph step | graph tok/s | % of batch ceiling |
|---|---|---|---|---|
| 1 | 10.24 ms | **10.03 ms** | 99.7 | 93.0% |
| 4 | 10.51 ms | 10.32 ms | 387.4 | 91.2% |
| 16 | 11.03 ms | 10.84 ms | 1476.6 | 90.0% |
| 64 | 13.14 ms | 12.86 ms | 4976.3 | 86.6% |

bs=1 = 99.7 tok/s (target >= 98.6; phase 2 single-request engine: 100.6). The gain is ~0.2-0.3 ms
per step at every size: the CPU launch time hidden behind the GPU. A separate run of the same
graph bench gave 99.3 / 387.6 / 1469.8 / 4978.9 tok/s. On battery (first, discarded run) the same
bench gave 76.9 tok/s at bs=1: the AC check matters.

Memory: the 9 graphs (B = 64..1, one shared pool) cost **304 MiB** of device memory (162 MiB
reserved by PyTorch, 142 MiB driver-side graph objects), measured with mem_get_info; capture
takes 0.9 s. The engine now sizes the KV pool after holding this back and after profiling the
worst step with the real runner: 1314 blocks (21k positions) at util 0.9, and a 2000-token
prefill + 64 decodes peaks at 85.7% of the device. (Before: 1588 blocks sized without the
runner's workspaces and graphs, which reached 91.9%, over the 90% limit.)

### Sub-step 6: batch-invariant mode (`EngineConfig(batch_invariant=True)`)

FlashInfer's batch-invariant GEMM and attention refuse sm_120 ("the limit is SM100 / SM103 /
SM107"), so both are our own Triton kernels (`qengine/kernels/bi_matmul.py`, `bi_attention.py`).

**GEMM tile choice** (`benchmarks/bi_matmul_bench.py`, all GEMMs of one forward, L2-cold
weights, vs cuBLAS 9.87 / 10.03 / 10.28 / 189.2 ms at M = 1 / 16 / 64 / 2048):

| config (BM, BN, BK, warps, stages) | M=1 | M=64 | M=2048 |
|---|---|---|---|
| (16, 64, 128, 4, 4) | 0.97x | 2.86x | 4.49x |
| (32, 64, 64, 4, 4) | 0.99x | 1.55x | 2.36x |
| **(64, 64, 64, 4, 3)**, used for M <= 64 | 1.01x | **0.99x** | 1.36x |
| **(128, 128, 64, 8, 3)**, used for M > 64 | 1.54x | 1.46x | **1.00x** |

All 11 configurations tried give bit-identical outputs (the K reduction is one chain of
16-wide mma steps whatever the tile), so switching configuration with M keeps invariance
(tested). A first version of this bench reused one weight copy and "beat" the bandwidth
roofline at M=1: the weights sat in the 32 MiB L2.

**End to end** (AC power; decode = graph-replayed steps; two interleaved rounds, they agree
within 0.1 ms):

| workload | default | batch-invariant | cost |
|---|---|---|---|
| decode B=1, context ~150 (`batch_decode_bench`) | 99.7 tok/s | 98.2 tok/s | -1.5% |
| decode B=64, context ~150 | 4976 tok/s | 5036 tok/s | +1.2% |
| decode B=1, context 1024 | 10.26 ms | 10.80 ms | +5% |
| decode B=1, context 8192 | 12.53 ms | 15.79 ms | **+26%** |
| decode B=4, context 4096 | 15.36 ms | 15.41 ms | 0% |
| decode B=16, context 1024 | 15.76 ms | 15.63 ms | -1% |
| prefill 2048 tokens | 174.0 ms | 183.0 ms | +5% |

The cost is concentrated where expected: one long request, where our attention has only 8
programs per layer (no split-KV) on 36 SMs. Accuracy (teacher-forced, 972 positions, mean error
over the fp32 top-50): reference 0.2651, default runner 0.1901, batch-invariant **0.1804**.

### Sub-step 7: serving at a fixed concurrency (`benchmarks/serving_bench.py`)

Closed loop: C requests always in flight, a finished one is replaced at once. Prompts: chat
messages of 64-512 tokens cut from the repo's CLAUDE.md files (fixed seeds), 128 output
tokens (ignore_eos). Full engine: profiled KV pool, token budget 2048, chunked prefill, prefix
caching, decode CUDA graphs. 4*C requests per run (at least 8), 1 warmup + 5 runs, AC power.
TTFT includes queueing; ITL = gaps between a request's consecutive tokens; p50/p99 over all
requests/gaps of the 5 runs. "% of ceiling" = throughput / decode-only bandwidth ceiling at
batch C (counts prefill time against us). "decode step %" = the decode-only steps' median
duration vs their own bandwidth ceiling (weights + C contexts of KV per step).

**Default mode** (KV pool 1313 blocks = 21,008 positions):

| C | requests | tok/s | vs C=1 | % of ceiling | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) | time in prefill steps | decode step % | prefill / decode tokens per run | preemptions | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 97.4 | 1.0x | 91.7% | 31.6 / 45.7 | 10.12 / 10.33 | 2% | 93.0% | 2,686 / 1,016 | 0 | 5.91 GiB |
| 4 | 16 | 354.9 | 3.6x | 86.1% | 91.5 / 138.2 | 10.63 / 10.89 | 6% | 91.3% | 4,358 / 2,032 | 0 | 5.96 GiB |
| 16 | 64 | 1041.9 | 10.7x | 71.6% | 160.0 / 395.8 | 12.36 / 108.31 | 21% | 89.1% | 19,499 / 8,128 | 0 | 5.97 GiB |
| 64 | 256 | **1782.1** | **18.3x** | 45.8% | 683.5 / 3056.1 | 17.64 / 177.52 | 47% | 93.6% | 95,010 / 32,448 | 383 | 5.97 GiB |

**Batch-invariant mode** (KV pool 1449 blocks: its graphs hold 154 MiB instead of 304):

| C | tok/s | vs default | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) | decode step % | preemptions |
|---|---|---|---|---|---|---|
| 1 | 94.6 | -2.9% | 35.8 / 56.9 | 10.42 / 10.66 | 90.4% | 0 |
| 4 | 351.2 | -1.0% | 93.1 / 149.7 | 10.71 / 10.97 | 90.6% | 0 |
| 16 | 1032.8 | -0.9% | 171.2 / 406.4 | 12.38 / 109.94 | 89.0% | 0 |
| 64 | 1780.0 | -0.1% | 536.7 / 2008.7 | 18.13 / 184.46 | 91.2% | 272 |

**Token budget 512 instead of 2048** (default mode, KV pool 1464 blocks: smaller activations):

| C | tok/s | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) | time in prefill steps | preemptions |
|---|---|---|---|---|---|
| 16 | 1043.0 | 93.5 / 425.1 | 12.47 / **47.54** | 24% | 0 |
| 64 | 1835.4 | 455.6 / 1867.7 | 18.58 / **55.50** | 56% | 235 |

What the numbers show (each backed by the columns above):
1. **Decode steps run at 89-94% of the bandwidth ceiling at every concurrency.** The low
   "% of ceiling" at C=64 is not decode inefficiency.
2. **At C=64 the workload is prefill-heavy:** 95k prefill vs 32k decode tokens per run (prompts
   average ~300 tokens, answers 128), and 47% of the time is in steps that carry prefill.
   Prefill is compute-bound (a 2048-token prefill takes ~174 ms), the decode ceiling ignores it.
3. **KV capacity limits C=64 on 8 GB:** 64 requests of ~424 tokens need ~27k positions, the pool
   has 21k, so 383 preemptions (recompute = extra prefill: 95k vs 88k prefill tokens with the
   larger budget-512 pool and 235 preemptions).
4. **ITL p99 is set by the mixed steps:** a decode token that shares a step with a 2048-token
   prefill chunk waits ~150-175 ms. Budget 512 cuts ITL p99 from 177.5 to 55.5 ms at C=64 and
   lowers TTFT p50/p99, at the same or higher throughput (bigger pool, fewer preemptions).
   This is the chunked-prefill trade-off vLLM and SGLang tune with the same knob.

**nsys, one B=64 decode step** (`scripts/profile_batch.py`, context 200-300, graph replay,
median of 100 steps): wall 16.75 ms, GPU busy 16.07 ms (0.68 ms host: plan, input copy,
argmax readback).

| op | kernels/step | time/step (µs) | share | bytes read/step | GB/s | % roofline |
|---|---|---|---|---|---|---|
| attention (FlashInfer decode) | 28 | 5589.0 | 34.8% | 1835.0 MB | 328 | 88.7% |
| gate_up_proj | 28 | 4051.8 | 25.2% | 1409.3 MB | 348 | 94.0% |
| down_proj | 28 | 2148.5 | 13.4% | 704.6 MB | 328 | 88.6% |
| lm_head | 1 | 1735.2 | 10.8% | 622.3 MB | 359 | 96.9% |
| qkv_proj | 28 | 1397.0 | 8.7% | 469.8 MB | 336 | 90.8% |
| o_proj | 28 | 746.5 | 4.6% | 234.9 MB | 315 | 85.0% |
| add_rmsnorm, qk_norm_rope, silu_mul, argmax, gathers | 117 | 345 | 2.1% | | | |
| **GEMMs + attention** | | 15667.9 | 97.5% | 5.276 GB | 337 | **91.0%** |

At B=64 the GEMMs are cuBLAS/CUTLASS tensor-core GEMMs (`cutlass_80_tensorop_bf16_s16816gemm
64x64`), no longer GEMVs; they still read every weight once per step, so the step stays
memory-bound, and attention (64 contexts of K/V) is now a third of it.

Demo (`scripts/demo_phase3.py`, default mode): 8 questions together 472 tok/s vs 100 tok/s
alone (4.7x); prefix cache TTFT 93.4 ms -> 11.8-14.6 ms with 992 of ~1025 tokens cached; 5/8
answers identical to running alone, the other 3 diverge at near-ties (fp32 gaps 0.006-0.12
against bf16 errors 0.21-0.43, same_engine rule). `--batch-invariant`: 8/8 identical.

### Phase 3 result (2026-12-18)

| criterion (docs/phase-3-plan.md section 6) | target | measured | evidence |
|---|---|---|---|
| bs=1 decode | >= 98.6 tok/s | 99.7 tok/s (graph runner), 97.4 tok/s in the serving loop incl. prefill | sub-step 5 table, serving table |
| throughput at 64 concurrent | >= 10x bs=1 | **18.3x** (1782 vs 97.4 tok/s) | serving table |
| prefix TTFT, 1000-token shared prefix | >= 3x lower | **7.2x** (88.6 -> 12.4 ms) | sub-step 4 |
| exact prefix hit counts | exact | 2832 of 2832 expected tokens | tests/test_engine.py |
| default mode: batched == alone | equal or near-tie | all divergences near-ties (fp32 verdict) | tests/test_engine.py, test_model_runner.py |
| batched accuracy (972 positions) | <= reference 0.2651 | 0.1901 (default), 0.1804 (batch-invariant) | test_model_runner.py, test_batch_invariant.py |
| batch-invariant mode | bit-identical | tokens and logits bit-identical (batch, chunking, preemption, prefix hits) | tests/test_batch_invariant.py |
| preemption stress, no leaks | all blocks back | yes, 3 preemptions in the test, 383 in the C=64 bench | tests/test_engine.py |
| no OOM, peak VRAM | report | peak 5.97 GiB allocated (KV pool 2.24 GiB), worst step 85.7% of the device | sub-step 5, serving table |

## Phase 4 (2026-12-18 .. 2026-12-19): sampling and structured output

Qwen3-1.7B, bf16, CUDA graphs, AC power, medians of 5 interleaved rounds. Details:
`docs/phase-4.md`, `docs/phase-4-plan.md` section 8.

**Decode step in the engine, all requests with the same settings, vs all-greedy**
(`benchmarks/sampling_bench.py --label fused_softmax`, 96 tokens, ignore_eos):

| mode | B=1 | B=16 | B=64 |
|---|---|---|---|
| greedy | 9.97 ms = 100.3 tok/s | 10.67 ms = 1499.5 tok/s | 12.25 ms = 5225.2 tok/s |
| temperature 0.7 | +0.7% | +0.8% | +1.5% |
| top-p 0.9 | +0.8% | +0.8% | +1.8% |
| min-p 0.05 | +0.9% | +1.0% | +1.7% |
| Qwen3: T 0.6, top-k 20, top-p 0.95 | +0.7% | +1.0% | +2.6% |
| Qwen3 + seed | +2.1% | +2.8% | +5.4% |
| Qwen3 + presence 1.5 + repetition 1.05 | +1.4% | +2.6% | +10.6% |
| Qwen3 + 5 logprobs | +1.7% | +2.9% | +5.8% |

**The fused softmax kernel.** The `sampling_default` run, made before the kernel (fp32 copy,
torch division and softmax, FlashInfer's fused top-k/top-p with k = V), gave at B=64:
temperature +5.9%, top-p +8.9%, min-p +11.2%.

**Structured output** (`benchmarks/structured_bench.py`, JSON schema with a long free-text
field, T 1.0, seeds; decode step vs unconstrained):

| C | free | json with overlap | json without overlap (fill after the forward pass) |
|---|---|---|---|
| 1 | 10.15 ms | 10.21 ms (+0.6%) | 10.42 ms (+2.6%) |
| 16 | 10.95 ms | 11.15 ms (+1.8%) | 11.82 ms (+7.9%) |
| 64 | 12.62 ms | 13.57 ms (+7.6%) | 15.53 ms (+23.1%) |

**Serving** (`benchmarks/serving_bench.py`, closed loop, 128 output tokens, same prompts as
phase 3):

| C | phase 3 greedy | phase 4 greedy | Qwen3 sampling | greedy + 20 logprobs | greedy + detokenization + stop search |
|---|---|---|---|---|---|
| 1 | 97.4 tok/s, ITL p50 10.12 ms | 97.2, 10.13 ms | 96.3 (-1.1%), 10.22 ms | 96.0, 10.25 ms | 97.1, 10.14 ms |
| 4 | 354.9 | | 350.7 (-1.2%) | | |
| 16 | 1041.9 | | 1029.9 (-1.2%) | | |
| 64 | 1782.1, ITL p50 17.64 ms | 1779.9, 17.68 ms | 1755.7 (-1.5%), 17.96 ms | 1719.7 (-3.4%), 18.19 ms | 1775.9, 17.73 ms |

**Sampler kernels at B=64 on real logits** (`scripts/profile_sampling.py`, nsys, median of 50
calls):

| mode | GPU µs | kernels (µs) |
|---|---|---|
| greedy | 29 | argmax 29 |
| temperature 0.7 | 207 | fused softmax 177, inverse CDF 29 |
| top-p 0.9 | 284 | fused softmax 194, FlashInfer top-p 90 |
| min-p 0.05 | 220 | fused softmax 189, inverse CDF 29 |
| Qwen3 | 241 | torch.topk 211, elementwise 10 |
| Qwen3 seeded | 585 | topk 227, seeded race 199, argmax 72, gather 63 |
| Qwen3 + penalties | 1260 | fp32 topk 700, penalty kernel 370, fp32 copy 117 |
| Qwen3 + 5 logprobs | 509 | topk 438 (sampler + logprobs), logsumexp+rank 36 |

**Kernel time of the building blocks, R=64:**

| block | µs |
|---|---|
| logprobs, N=0 | 1067 (fp32 log_softmax) -> 37 (one-pass kernel) |
| logprobs, N=20 | 1735 -> 254 |
| penalty kernel | 340-358 (~127 MB moved, ~96% of roofline) |
| grammar bitmask fill (CPU, 64 matchers, single thread) | ~45 (4 threads: 120) |
| XGrammar mask apply (Triton, fp32) | 135 |

Detokenization on the CPU: 0.94 µs per token, or 1.38 µs with 2 stop strings.

### Phase 4 result (2026-12-19)

| criterion (docs/phase-4-plan.md section 6) | target | measured |
|---|---|---|
| distributions | chi-square p > 1e-3, >= 100k draws | 9 unseeded + 9 seeded cases pass |
| penalties | bit-exact vs HF | yes, over 6 steps x 14 requests |
| logprobs | within 1e-5 | yes (fp64 reference) |
| seeds | identical in any batch and after preemption (batch-invariant) | yes |
| streaming / stop strings | joined == full text, no U+FFFD; every split | yes |
| structured output | 100% of >= 200 at T 1.0 | 210/210 (+ 16-preemption run) |
| greedy bs=1 | >= 97.7 tok/s | 100.3 tok/s |
| top-k/top-p bs=1 / B=64 | <= 3% / <= 5% | +0.7% / +2.6% (Qwen3); top-p only +0.8% / +1.8% |
| JSON ITL bs=1 | <= 10% | +0.6% |
| peak VRAM | report | 5.91-5.99 GiB |

## Phase 5: API server (2026-12-23)

Qwen3-1.7B, AC power, balanced profile, KV pool 1313 blocks, token budget 2048, max 64 sequences,
decode CUDA graphs, prefix caching. Workload of `serving_bench.py`: prompts 64-512 tokens, 128
output tokens (ignore_eos), greedy, detokenized. HTTP: `benchmarks/serve_bench.py` against
`scripts/serve.py`, prompts as token ids to `/v1/completions`, SSE; times measured by the client.
1 warmup + 5 runs, median; runs interleaved HTTP A1, in-process B1, HTTP A2, in-process B2.

**API overhead (success criterion 5):**

| C | metric | in-process B1 / B2 | HTTP A1 / A2 | difference | limit |
|---|---|---|---|---|---|
| 1 | TPOT p50 | 10.13 / 10.14 ms | 10.20 / 10.19 ms | +0.6% | ≤ +3% |
| 1 | TTFT p50 | 31.7 / 31.9 ms | 32.5 / 32.8 ms | +0.85 ms | ≤ +5 ms |
| 1 | throughput | 97.4 / 97.0 tok/s (91.7 / 91.3% of ceiling) | 96.7 / 96.8 tok/s | -0.5% | - |
| 64 | throughput | 1788.1 / 1787.2 tok/s | 1781.8 / 1788.8 tok/s | 99.8% | ≥ 95% |
| 64 | TTFT p50 / p99 | 682.0 / 3054 ms | 684.3 / 3066 ms | +2 ms | - |
| 64 | ITL p50 / p99 | 17.65 / 175.7 ms | 17.67 / 176.2 ms | ~0 | - |

Stop string effect (HTTP, C=1): with a 19-character stop string that never matches, TTFT p50 of
the first *visible text* is 69.5 ms (p99 175.1) instead of 32.5 ms: the detokenizer holds back
len(stop) - 1 characters (phase 4 rule, as vLLM). TPOT is not affected (9.88 ms).

**Open loop, Poisson arrivals, 200 requests (HTTP):**

| rate | throughput | TTFT p50 / p99 | TPOT p50 / p99 | ITL p50 / p99 | E2E p50 |
|---|---|---|---|---|---|
| 4 req/s | 493.2 tok/s | 37.4 / 103.2 ms | 12.09 / 13.93 ms | 11.23 / 41.38 ms | 1576.7 ms |
| 10 req/s | 1173.3 tok/s | 48.1 / 137.8 ms | 16.48 / 20.02 ms | 13.36 / 57.13 ms | 2164.7 ms |

**IPC (`benchmarks/ipc_bench.py`):** msgspec encode/decode 0.2/0.4 µs (1 output), 2.3/6.6 µs (64),
8.1/23.2 µs (64 with 5 logprobs) vs pickle 1.8/1.4, 13.3/10.6, 50.2/35.1 µs; ZMQ round trip p50
49.9 / 68.9 / 130.6 µs.

**Memory:** engine core process 6584 MiB in nvidia-smi (CUDA context included); torch peak in the
in-process runs 5.91-5.97 GiB (phase 4: 5.91-5.99); API process 0 MiB.

**Tool calls (criterion 4):** 176/176 valid at T=1.0 (0.6B, 36 requests x n=4).

Results: `benchmarks/results/serve_phase5_http_a{1,2}.json`, `serving_phase5_inproc_b{1,2}.json`,
`serve_phase5_poisson_r{4,10}.json`, `serve_phase5_http_stop_c1.json`, `ipc_phase5.json`.

## Phase 6: quantization (started 2026-12-30)

### Sub-step 1: GEMM speed per weight format (`benchmarks/quant_gemm_bench.py`)

Setup:
- RTX 5070 Laptop on AC power, `balanced` profile.
- FlashInfer 0.7.7 with prebuilt sm_120 kernels (`flashinfer-jit-cache-sm120f`).
- Shapes: the fused linear layers from each model's `config.json`.
- Weight copies rotate through at least 256 MiB, so every read comes from DRAM.
- Timing: each call is captured into a CUDA graph and replayed (GPU time only, as in our decode step); median of 7 replays of at least 20 calls.
- Every kernel's output was checked against fp32 math on its own quantized operands before timing.
- Activation quantization is not included (it is timed separately below).
- Floor = weight bytes / 370.2 GB/s.

**One decode token's linear-layer GEMMs at M = 1**, summed over all layers. The LM head is not included; it stays bf16.

| Model | bf16 (cuBLAS) | FP8 block-wise (FlashInfer groupwise) | FP8 per-tensor (cuBLASLt) | NVFP4 (FlashInfer CUTLASS) |
|---|---|---|---|---|
| Qwen3-1.7B | 8.02 ms (94.9% of floor) | **4.20 ms (90.6%)** | 4.88 ms (78.0%) | **2.73 ms (78.6%)** |
| Qwen3-4B-2507 | 21.06 ms (93.2%) | **10.77 ms (91.2%)** | 12.09 ms (81.2%) | **6.89 ms (80.2%)** |

**Same GEMMs at M = 512** (a prefill chunk): 1.7B 36.0 / 17.8 / 14.4 / 5.7 ms; 4B 98.8 / 49.4 / 34.7 / 15.0 ms (same column order).

Findings:
- **The FP8 block-wise kernel wins at decode on both models.** It reaches 91% of the floor; it is the official Qwen format; NVIDIA's per-tensor cuBLASLt kernel is slower at M = 1. At M = 512, per-tensor is faster (no per-block scale work), but it is a different, lower-quality format. We keep block-wise everywhere.
- **Eager vs graph timing.** FlashInfer's NVFP4 wrapper costs about 38 µs of CPU per call:
  - Eager timing makes every NVFP4 GEMM look like 38-44 µs, whatever its size.
  - In a CUDA graph the real GPU time shows: 10.9-92 µs depending on shape.
  - `nvfp4_quantize` costs 14.4 µs eager vs 1.1-1.6 µs in a graph.
  - Decode runs as a graph, so this does not matter there. It does matter for eager prefill: 4 GEMMs × 36 layers × 38 µs ≈ 5.5 ms of CPU per forward (sub-step 5).
- **Not available on sm_120:**
  - `mm_bf16_fp8` (W8A16): no backend.
  - `fp8_blockscale_gemm`: SM90 only.
  - `torch._scaled_mm` block-wise: "Invalid scaling configuration".
- **Projection for criterion 2 (an estimate, not a measurement).** 4B FP8 decode: 10.77 ms GEMMs + about 2.1 ms bf16 LM head (0.778 GB at about 370 GB/s) + attention and norms gives roughly 13.3 ms per token. That is about 75 tok/s, 89% of the 83.9 tok/s ceiling, against a target of at least 67.1. To be measured in sub-step 3.

## 2026-12-30: phase 6, final measurements (FP8, NVFP4, FP8 KV cache)

Setup:
- AC power, `balanced` profile, quiet machine (no download running).
- SM clock about 2,720 MHz. While a download ran, the clock fell to about 1,450 MHz and FP8 GEMMs got about 14% slower; those runs were discarded.
- Ceiling = file weight bytes read per token / 370.2 GB/s.

### Batch size 1 (`benchmarks/engine_bench.py`)

19-token prompt, 128 new tokens, 5 runs, median.

| Model | Format | Weights read per token | Ceiling | Decode | % of ceiling | TTFT | Peak VRAM |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | bf16 | 3.44 GB | 107.3 tok/s | 100.5 tok/s | 93.7% | - | 3.81 GiB |
| Qwen3-1.7B | FP8 (Qwen, block-wise) | 2.04 GB | 181.3 | **155.1** | 85.5% | - | 2.58 GiB |
| Qwen3-1.7B | NVFP4 (ours, act search) | 1.42 GB | 259.7 | **197.9** | 76.2% | 15.3 ms | 2.01 GiB |
| Qwen3-4B-2507 | FP8 (Qwen) | 4.42 GB | 83.7 | **73.6** | **87.9%** | 14.2 ms | 4.98 GiB |
| Qwen3-4B-2507 | NVFP4 (ours) | 2.83 GB | 130.6 | **101.4** (repeat run: 100.5) | 77.6% | 19.9 ms | 3.45 GiB |

Criterion 2 is met: 4B FP8 runs at 73.6 tok/s, above the 67.1 tok/s target (80% of the ceiling).

NVFP4 had no speed target. Its GEMMs ran at about 80% of the floor in sub-step 1, and that gap carries over to the whole decode step.

### Concurrent requests (`benchmarks/serving_bench.py`)

Total generated tok/s, per concurrency level.

| 4B model | KV cache | KV room | C=1 | C=4 | C=16 | C=64 | TTFT p50 at C=64 |
|---|---|---|---|---|---|---|---|
| FP8 | bf16 | 6,944 tokens | 71.1 | 262.4 | 725.3 | 784.7 | 6,415 ms |
| FP8 | **fp8** | 16,592 | 70.7 | 266.8 | 814.8 | **1,299.2** | 1,182 ms |
| NVFP4 | bf16 | 18,000 | 100.1 | 379.2 | 1,129.1 | 1,881.6 | 525 ms |
| NVFP4 | **fp8** | 36,992 | 99.7 | 381.7 | 1,203.1 | **2,679.9** | 114 ms |

At C=64 the FP8 model with a bf16 KV cache runs out of KV room: requests wait and are preempted. The FP8 KV cache, or the smaller NVFP4 weights, leave room for all 64 requests.

### Quality (`benchmarks/quality_eval.py`)

**WikiText-2.** 8 × 512 tokens of the test split, teacher forced (every format sees the same tokens). KL and top-1 are measured against bf16. The 4B bf16 reference runs in HF transformers on the CPU.

| Model | Format | PPL | vs bf16 | KL | top-1 |
|---|---|---|---|---|---|
| 1.7B | bf16 | 21.81 | - | - | - |
| 1.7B | FP8 | 22.07 | +1.2% | 0.017 | 94.2% |
| 1.7B | NVFP4 RTN | 26.17 | +20.0% | 0.263 | 78.2% |
| 1.7B | NVFP4 act search | 23.99 | +10.0% | 0.192 | 79.9% |
| 4B | bf16 | 14.13 | - | - | - |
| 4B | FP8 | 14.20 | +0.5% | 0.008 | 95.8% |
| 4B | NVFP4 RTN | 15.33 | +8.5% | 0.112 | 85.4% |
| 4B | NVFP4 act search | 15.08 | +6.7% | 0.095 | 86.5% |

**GSM8K.** First 200 test problems, greedy decoding through the engine, non-thinking, up to 1024 new tokens. With 200 problems the standard error is about ±2.5 to 3 points.

| Model | bf16 | FP8 | FP8 + FP8 KV | NVFP4 RTN | NVFP4 act | NVFP4 act + FP8 KV |
|---|---|---|---|---|---|---|
| 1.7B | 79.5% | 80.0% | - | 69.0% | 71.5% | - |
| 1.7B, bf16 weights + FP8 KV | 77.0% | | | | | |
| 4B | (does not fit the GPU) | 94.0% | 94.5% | 91.5% | 92.0% | 91.5% |

What the results show:
- **FP8 is nearly free.** Perplexity rises by 0.5-1.2%, and GSM8K stays within noise.
- **NVFP4 costs real quality**, more on the smaller model: 4B +6.7% PPL and -2 points on GSM8K; 1.7B +10% PPL and -8 points.
- **The activation-weighted scale search** recovers about a third of the 4B perplexity loss and half of the 1.7B loss. It has no run-time cost.
- **The FP8 KV cache's quality effect stays within GSM8K noise** (4B FP8 94.0% → 94.5%; 1.7B 79.5% → 77.0%).

The nsys kernel breakdown of 4B FP8 decode was recorded at the low clock, during a download:
- GPU busy time per step: 15.34 ms.
- FP8 GEMMs: 12.04 ms, 144 calls.
- bf16 LM head: 2.36 ms.
- Attention: 0.38 ms.

The shares are informative, but the absolute times are about 14% too high.

## Phase 7: speculative decoding (2026-12-30)

Settings:
- Qwen3-1.7B bf16, batch size 1, greedy, non-thinking template, 256 new tokens.
- 3 prompts per task; 1 warmup + 5 runs per prompt, median; AC power.
- `benchmarks/spec_bench.py`, results in `benchmarks/results/spec_*.json`.

Decode tok/s excludes the prefill. The cell format is tok/s (speedup vs none, tokens per target forward).

| Method | k | chat | code edit | summarize | KV room |
|---|---|---|---|---|---|
| none | – | 99.7 (1.00×, 1.00) | 99.2 (1.00×, 1.00) | 98.6 (1.00×, 1.00) | 21,984 |
| n-gram | 2 | 102.1 (1.02×, 1.04) | 130.3 (1.31×, 1.34) | 104.9 (1.06×, 1.08) | 21,008 |
| n-gram | 4 | 102.3 (1.03×, 1.04) | 139.2 (1.40×, 1.43) | 106.4 (1.08×, 1.10) | 21,008 |
| n-gram | 6 | 102.3 (1.03×, 1.04) | 143.4 (1.45×, 1.47) | 106.4 (1.08×, 1.10) | 21,008 |
| EAGLE-3 | 2 | 131.1 (1.31×, 1.59) | 167.6 (1.69×, 2.05) | 137.0 (1.39×, 1.68) | 15,968 |
| EAGLE-3 | 3 | 128.1 (1.28×, 1.67) | 175.6 (1.77×, 2.30) | 132.8 (1.35×, 1.75) | 15,968 |
| EAGLE-3 | 4 | 119.9 (1.20×, 1.68) | 171.2 (1.73×, 2.41) | 124.8 (1.27×, 1.78) | 15,968 |
| EAGLE-3 | 6 | 107.2 (1.08×, 1.70) | 156.6 (1.58×, 2.49) | 111.3 (1.13×, 1.79) | 15,968 |
| draft 0.6B | 2 | 120.6 (1.21×, 2.20) | 139.3 (1.40×, 2.54) | 131.8 (1.34×, 2.43) | 4,320 |
| draft 0.6B | 3 | 112.3 (1.13×, 2.48) | 142.2 (1.43×, 3.14) | 128.2 (1.30×, 2.88) | 4,320 |
| draft 0.6B | 4 | 103.6 (1.04×, 2.70) | 138.9 (1.40×, 3.61) | 122.9 (1.25×, 3.27) | 4,320 |
| draft 0.6B | 6 | 88.1 (0.88×, 2.98) | 129.4 (1.30×, 4.33) | 114.9 (1.16×, 3.97) | 4,320 |

Peak memory: 5.92 GiB (n-gram) and 6.13 GiB (EAGLE-3 / draft), against 5.93 GiB for the baseline.

**Compared with the roofline:**
- The batch-size-1 ceiling of plain decoding is 107.6 tok/s (phase 0: 3.441 GB of weights at 370.2 GB/s).
- The baseline here, 99.7 tok/s, is 92.7% of it.
- EAGLE-3 reaches 131.1 tok/s on chat (1.22× the ceiling) and 175.6 tok/s on code edits (1.63×). One weight read now yields more than one token, so the ceiling no longer bounds speed.

**Cost per draft step** (from time per pass = tokens per pass / tok/s):
- EAGLE-3 ≈ 0.95 ms, mostly CPU launch work.
- Draft model ≈ 3.9 ms.

**Demo** (`scripts/demo_phase7.py`, code prompt, 300 tokens):
- none: 98.8 tok/s;
- n-gram k=4: 154.2 tok/s;
- EAGLE-3 k=3: 197.6 tok/s;
- draft k=2: 140.7 tok/s.

The text is identical for all four.
