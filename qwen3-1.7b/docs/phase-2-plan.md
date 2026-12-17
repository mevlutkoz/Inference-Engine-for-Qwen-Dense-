# Phase 2 plan: single-user speed

Status: **approved** (2026-12-15)

## 1. What will we do in this phase?

We turn the phase 1 reference model into a fast batch-size-1 engine: a KV cache with separate
prefill and decode paths, preallocated memory, fused weights, FlashInfer attention, fused small
kernels (one written by us in Triton) and a CUDA-graph-captured decode step. Every step is
measured before/after and re-checked for correctness against the phase 1 reference.

## 2. Why is it needed?

Phase 1 is correct but slow, measured (Qwen3-1.7B bf16, balanced):

| Context | ms / step | tok/s | % of 107.6 ceiling |
|---|---|---|---|
| 1 | 16.2 | 61.9 | 57.5% |
| 1000 | 191.6 | 5.2 | 4.9% |

Two separate problems:
1. **Recomputation:** without a cache, every step reprocesses the whole context (cost grows with
   context, attention quadratically). Fix: KV cache.
2. **Overhead at short context:** even one token takes 16.2 ms while reading the weights takes
   9.3 ms. The gap is CPU launch overhead (hundreds of small kernels per step), unfused small ops
   (each one re-reads its input from VRAM) and Python. Fix: fusion + CUDA graphs.

Target (CLAUDE.md, raised after phase 0): **>= 90% of the ceiling**. Measured with the same
protocol as the phase 0 HF baseline (23-token chat prompt, thinking off, 128 new tokens,
3 warmups, 5 reps, median; ceiling at the average decode context 107.3 tok/s):
**>= 96.6 tok/s, i.e. TPOT <= 10.35 ms.** HF's best (static cache + torch.compile) is 91.9 tok/s.

## 3. Options and SOTA

| Topic | Option | Who uses it | Pros | Cons |
|---|---|---|---|---|
| KV cache layout | **Contiguous per sequence `[layers, max_len, kv_heads, head_dim]`** | gpt-fast, HF static cache | Simple, fixed shapes (graph-friendly) | Wastes memory with many requests |
| | Paged blocks | **vLLM, SGLang (SOTA for serving)** | No fragmentation, prefix sharing | Block tables; that is phase 3 |
| Attention kernel | Our matmul+softmax (phase 1) | reference | Readable | Materializes [H, T, T] scores; slow |
| | `F.scaled_dot_product_attention` | HF sdpa, gpt-fast | Built in | Generic; decode with GQA not optimal |
| | **FlashInfer prefill/decode** | **vLLM, SGLang default on many GPUs (SOTA on sm_120)** | Tuned for decode + GQA, paged-ready, tested on this GPU in phase 0 | External library |
| | FlashAttention-3/4 | Hopper / sm_100 only | | **Does not run on sm_120** |
| Small-op fusion | `torch.compile` (Inductor -> Triton) | vLLM V1, gpt-fast | Automatic, often very good | Opaque, compile time, recompiles on shape change |
| | **Hand-written Triton** | SGLang, Liger, unsloth | Full control, learnable | Our code to test |
| | FlashInfer fused kernels (`fused_add_rmsnorm`, `fused_qk_rmsnorm_rope`, `silu_and_mul`) | **SGLang, vLLM (custom CUDA ops)** | Production-tuned | Black box |
| CPU overhead | **CUDA graph capture of the decode step** | **vLLM, SGLang (SOTA)** | Whole step = one launch | Static shapes/addresses required |
| | `torch.compile(mode="reduce-overhead")` | gpt-fast, HF compiled | One line | Less control, harder to debug |
| Weight layout | **Fused QKV and gate_up matrices** | vLLM, SGLang | Fewer, larger GEMMs (better bandwidth) | Loader must concatenate shards |

**SOTA for bs=1 decode today:** contiguous or paged KV + FlashInfer/FA attention + fused norm/
rope/activation kernels + full CUDA graph of the decode step, with weights read once per token
(fused projections). gpt-fast reached a similar result with torch.compile alone; vLLM V1 combines
torch.compile with CUDA graphs.

## 4. Our choices and why

- Follow the roadmap order: KV cache -> static memory -> fused weights -> FlashInfer -> fused
  kernels -> CUDA graphs -> profiling. Each step is one idea, measured alone, so we know what each
  contributes.
- Contiguous KV cache now (max_len default 4096: 4096 tokens x 112 KiB (all 28 layers, K and V) = **448 MiB**);
  paging is phase 3.
- Kernel fusion: measure `torch.compile` first, then FlashInfer's fused kernels, then **our own
  Triton fused residual-add + RMSNorm**, and compare all three. Keep the fastest that passes the
  tolerances; keep the others as tested alternatives.
- Our own CUDA graph capture (not `reduce-overhead`), so the mechanism is visible and reusable
  for phase 3's multi-batch-size graphs.
- The phase 1 model stays as the **reference path** (selectable attention backend `"torch"`), so
  fp32 tests keep running (FlashInfer supports only fp16/bf16).
- No new dependency: FlashInfer, Triton, torch.compile and Nsight Systems (`/usr/local/cuda/bin/nsys`,
  system install, profiling without sudo: CPU sampling off) are already available.

## 5. Sub-steps

1. **KV cache + prefill/decode split + benchmark harness.** `qengine/cache/kv_cache.py` (contiguous),
   attention writes new K/V and reads the cache; `qengine/engine/generate.py` (prefill once, then
   one token per step); `benchmarks/engine_bench.py` (same protocol as HF baseline: TTFT, TPOT,
   tok/s, % of ceiling, peak VRAM). Expect the biggest jump at long context.
2. **Static memory.** Preallocated cache and decode buffers, positions/slots as tensors, no
   allocation inside the decode step (checked with the allocator's counters). Prerequisite for graphs.
3. **Weight fusion.** One `qkv_proj` [q+k+v, hidden] and one `gate_up_proj` [2 x inter, hidden];
   loader concatenates shards (renaming table). Measure.
4. **FlashInfer attention** for prefill (`single_prefill_with_kv_cache`, causal) and decode
   (`single_decode_with_kv_cache`), correctness against our torch attention. Measure.
5. **Fused kernels.** residual-add + RMSNorm, QK-Norm + RoPE, SiLU x mul: (a) torch.compile,
   (b) FlashInfer fused ops, (c) our Triton residual-add + RMSNorm. Kernel-level tests, timings,
   comparison table.
6. **CUDA graph for decode.** Capture once per max_len, replay per token; static input/output
   buffers. **Nsight Systems timeline before/after** to show the CPU-overhead gaps disappearing.
7. **Profiling + wrap-up.** `nsys` per-kernel breakdown of one decode step (table: kernel, time,
   bytes, achieved GB/s), contribution table of every step in BENCHMARKS, `docs/phase-2.md`, demo,
   comprehension questions.

## 6. Success criteria and tolerances (fixed now)

| Check | Model / dtype | Criterion |
|---|---|---|
| Decode speed (protocol in section 2) | 1.7B bf16 | **>= 96.6 tok/s (>= 90% of 107.3)** |
| Cached vs reference logits, every decode step | 0.6B fp32, torch attention, TF32 off | max abs diff <= 1e-3, argmax identical (phase 1 bound) |
| Greedy, 4 phase-1 prompts x 50 tokens + one 200-token run | 1.7B bf16, final engine vs phase 1 reference | identical, or first divergence is a near-tie (phase 1 rule: bf16 gap <= 1 step AND fp32 gap < measured bf16 error) |
| Prefill logits | 1.7B bf16, 1 / 26 / 1000 tokens | argmax identical except near-ties (same rule) |
| FlashInfer attention vs torch attention | bf16, kv_len 1..4096, prefill + decode | atol = rtol = 1e-2 (phase 0 FlashInfer test bound) |
| Fused norm / activation kernels vs torch | bf16 | every element within 1 bf16 step of the torch result |
| No allocation in decode step | | allocator counters unchanged across 100 decode steps |
| Memory | | peak VRAM reported each sub-step; KV cache bytes = 112 KiB x max_len |
| Full suite | | `uv run pytest` green, phase 0 and 1 tests included |

Tolerance reasoning: kernels that reorder fp32 sums cannot be bit-identical to torch, but they
must stay within bf16 rounding (1 step). A real bug (wrong pairing, wrong eps, missing residual)
gives errors of many steps.

## 7. Risks and open questions

- **GEMV efficiency.** At bs=1 every linear layer is a matrix-vector product; cuBLAS bf16 GEMV may
  not reach 370 GB/s on every shape (LM head 151936 x 2048 = 0.62 GB is 18% of all bytes).
  Step 7's profile will show it; if it blocks the 90% target, options (custom Triton GEMV, split-K)
  will be proposed before any work.
- **Thermals / power profile:** all measurements in "balanced", as in phase 0; noted per run.
- **nsys version** (2026.1.3, from the system CUDA 13.3 install) must work with driver 595.99.02;
  verified with a tiny trace in sub-step 6 before relying on it.

## 8. Change log

**2026-12-15, sub-step 2: "no allocation in decode step" split into what eager mode can and
cannot guarantee.** Measured: an eager decode step launches ~1680 kernels and makes ~1920
caching-allocator allocations (every PyTorch op returns a new tensor); zero is impossible
without graphs. Sub-step 2 now guarantees and tests: no host->device copy in decode, no new
cudaMalloc segment and no memory growth over 100 steps, RoPE table bit-identical, copy-free GQA.
The original criterion, **allocator counters unchanged across 100 decode steps, is kept
unchanged and moves to sub-step 6** (CUDA graph replay performs no allocator calls).

**2026-12-15, sub-step 4: FlashInfer test reference made explicit.** The tolerance row says
"FlashInfer vs torch attention, atol = rtol = 1e-2 (phase 0 FlashInfer test bound)". The phase 0
test compares against a reference computed in **fp32** from the same bf16 inputs. A first test
compared against our **bf16** torch path instead and failed on 2 of 9 shapes (1.6e-2 and 2.3e-2):
measured against fp32, FlashInfer's error is <= 9.0e-3 on every shape while our bf16 torch path
(which, like HF eager, rounds the softmax probabilities to bf16 before P@V) errs up to 2.0e-2.
The test now uses the fp32 reference as phase 0 did (tolerance unchanged) and additionally
requires FlashInfer's error to be no larger than our bf16 path's.

## 9. Progress and handoff (updated 2026-12-17: phase 2 complete)

Read this section first when resuming phase 2 in a new session. Change-log entries for
sub-steps 5a-6 were appended after this section (end of file); they belong to section 8.

| Sub-step | Status | Commit | Standard run (23-tok prompt) |
|---|---|---|---|
| 1. KV cache + prefill/decode + `engine_bench.py` | done | 60030c5 | 65.8 tok/s (61.3%) |
| 2. Static memory | done | d8fae05 | 70.7 tok/s (65.9%) |
| 3. Fused qkv / gate_up + `EngineConfig` + packed loader | done | ecbeae2 | A/B -0.5 ms TPOT |
| 4. FlashInfer prefill + decode | done | 57940db | 85.1 tok/s (79.4%) |
| 5a. Triton add+RMSNorm | done | c21cc9e | 89.0 tok/s (83.0%) |
| 5b. Triton QK-Norm+RoPE, SiLU x mul | done | fd7214d | 99.4 tok/s (92.6%) |
| 5c. Comparison vs torch.compile / FlashInfer fused ops | done | 36c1288 | defaults stay Triton |
| 6. CUDA graph decode (+ K/V write fused into QK kernel) | done | c8f5576 | **100.6 tok/s (93.8%)**, TPOT 9.94 ms |
| 7. Profiling table, docs/phase-2.md, demo, questions | done | (this commit) | 97% of a step = GEMVs at 97.1% of roofline |

**Phase 2 is complete.** Summary: `docs/phase-2.md`. Next: phase 3, only when the user says so.

Target >= 96.6 tok/s (90%): **reached** (sub-step 5b) and kept. Long prompt (972 tok): 97.9 tok/s
(94.1%). Peak VRAM 3.81 / 3.84 GiB. Full suite: 197 passed.

How things work now (so nothing has to be rediscovered):
- `build_model(dir, device, dtype, engine=None)` = phase 1 reference (mirrors HF, bit-identical
  tests). `engine=EngineConfig()` = engine path. Flags in `qengine/config.py::EngineConfig`:
  `fuse_weights`, `attention_backend` (flashinfer|torch), `norm_backend` (triton|torch|flashinfer),
  `qk_norm_rope_backend` (triton|torch), `act_backend` (triton|torch|flashinfer), `cuda_graph`
  (needs attention_backend=flashinfer). Defaults = fastest correct config.
- Our kernels: `qengine/kernels/` (add_rmsnorm, qk_norm_rope (also writes K/V into the cache at GPU
  positions), silu_mul). All launch with `enable_fp_fusion=False` and use torch's sum*(1/N): HF's
  bf16 rounding points are kept (see change log 5b: FMA contraction found in the PTX).
- Decode: `qengine/engine/generate.py` (prefill eager; decode = graph replay when cuda_graph),
  `qengine/engine/cuda_graph.py` (DecodeGraph: capture, plan/replay, address guard, weakref to the
  cache), `qengine/cache/kv_cache.py` (contiguous cache + paged view, FlashInfer
  BatchDecodeWithPagedKVCacheWrapper, `plan_decode`, `store_at`).
- Correctness: `tests/test_kv_cache.py` (0.6B fp32 eager torch path bound 1e-3; 1.7B greedy with the
  "engine" near-tie rule; 972-position average accuracy vs HF fp32 <= reference's),
  `tests/test_fused_kernels.py` (per-kernel, real activations vs fp64 ideal),
  `tests/test_static_memory.py` (eager: prompt-only H2D; graph: zero allocator calls over 100
  steps, H2D = 4 plan copies/step, graph == eager). Rules: plan section 8 + entries after this section.
- Speed: `benchmarks/engine_bench.py --label X [--long] [--disable cuda_graph ...] [--set field=value]`;
  contributions by interleaved A/B, one run per command, laptop on AC
  (`cat /sys/class/power_supply/ADP0/online` = 1). Op-level: `benchmarks/fused_kernels_bench.py`.
- Profiling: `scripts/profile_decode.py record|analyse|timing` (nsys 2026.1.3 works; reports in
  git-ignored `profiles/`; SQLite tables NVTX_EVENTS, CUPTI_ACTIVITY_KIND_KERNEL, StringIds).
- Results: `docs/BENCHMARKS.md` (phase 2 table + A/B notes for every sub-step, nsys table).

Sub-step 7 to do (then phase end protocol, CLAUDE.md 5.3, and STOP):
1. Per-kernel table of one graph decode step from nsys (kernel, count, time, bytes, GB/s):
   GEMVs (q/k/v fused 4096x2048, o 2048x2048, gate_up 12288x2048, down 2048x6144, lm_head
   151936x2048) bytes = weight bytes; compare with the 370 GB/s roofline. Known: 113 GEMVs =
   9.54 ms (~97.5%); FlashInfer paged decode ~4.7 us/layer at ctx 100; our kernels ~1 us each.
   Note nsys --cuda-graph-trace=node inflates per-kernel times slightly; say so.
2. BENCHMARKS: contribution table of all sub-steps (1..6) in one place.
3. `docs/phase-2.md` in the CLAUDE.md 6 format (summary, problem, idea + diagrams, alternatives,
   decisions, code tour, flow, measurements, try it yourself, open questions).
   Open questions to list: QK kernel slow at prefill (1 warp per token-head; 2x torch.compile at
   T=972), graph only for bs=1 decode (phase 3: several batch sizes), plan() H2D per step,
   CUDA-graph gain small because GPU-bound; remaining gap to ceiling = GEMV efficiency + ~170
   small kernels.
4. `scripts/demo_phase2.py` the user can run (chat prompt, streams tokens, prints tok/s and the
   eager-vs-graph comparison), `requirements.lock` update (`uv pip freeze --python .venv/bin/python`),
   README status, glossary check.
5. 3-5 comprehension questions in Turkish, no answers until "cevapları göster". Stop.

Environment notes: the user's shell has another virtualenv active (`VIRTUAL_ENV=~/ai/.venv`);
`uv run` ignores it, but `uv pip freeze` needs `--python .venv/bin/python`. FlashInfer JIT-builds
new kernels on first use (prints "Building JIT module"; minutes the first time, cached after).
Never wait with `pgrep -f <pattern>` inside the command containing the pattern (self-match).

**2026-12-16, sub-step 5: tolerance for fused kernels and the engine near-tie rule (approved by
the user, option A).** Measured on a real 1.7B prefill (972 tokens, residual outliers ~15000):
our Triton add+RMSNorm differs from eager torch in a few dozen of 2M elements per call, by up
to **2** bf16 steps (criterion said 1). Cause: (1) a different fp32 summation order of the 2048
squares moves the normalized value by 1 bf16 step in rare cases (torch's internal reduction
order cannot be reproduced); (2) the weight multiply rounds again (double rounding; gains reach
~150), turning 1 step into up to 2. Accuracy against an fp64-ideal result (exact variance, same
bf16 roundings as HF) over 111M elements: **torch 655 mismatches, Triton 582**, so the kernel is
not less accurate, it rounds differently. The engine greedy test then diverged on long_doc at
step 9 with a reference top-2 gap of 2 bf16 steps (fp32 gap 0.40 < bf16 error 0.42): not a
near-tie under the phase 1 rule. Every fusion option (Triton, FlashInfer, torch.compile) faces
this, because none reproduces eager torch's reduction order.
New criteria:
- *Fused norm vs torch:* every output element within **2** bf16 steps, AND on real model
  activations the number of elements that differ from the fp64-ideal result must not exceed
  torch's own count (`tests/test_fused_kernels.py`).
- *Engine vs reference greedy (`test_kv_cache.py`), "engine" rule:* a divergence is accepted if
  |fp32 gap| <= the REFERENCE's measured bf16 error at that position AND our bf16 error <= the
  reference's. The budget comes only from the reference, so a buggy engine cannot enlarge it
  (the phase 1 rule took the max of both sides). Phase 1 tests (reference vs HF) keep the phase
  1 rule unchanged.
- Evidence the new rule still catches bugs: eps 100x too large in the fused kernel fails 3 of 4
  prompts (our error 1.5-2.2x the reference's). The phase 1 rule would have PASSED one_token
  for that mutant (its error budget was widened by the buggy side). With the correct kernel all
  three divergences pass with our error below the reference's (0.08 vs 0.13, 0.16 vs 0.42,
  0.36 vs 0.42).

**2026-12-16, sub-step 5b: two refinements of the sub-step 5a rule (approved by the user).**
1. *RoPE outputs are compared at pair scale.* The Triton QK-Norm + RoPE kernel differs from eager
   torch by at most 2 bf16 steps when the step is taken at the magnitude of the rotated pair
   sqrt(x_j^2 + x_{j+64}^2); per single output it reached 128 "steps", always on near-zero
   outputs where a*cos - b*sin nearly cancels (the absolute error is set by |a|, |b|). Accuracy
   vs fp64-ideal on 43M real q/k elements: torch 239 mismatches, Triton 229.
2. *The engine rule's "our error <= reference error at the divergence position" is replaced by an
   average over all positions.* At one position the comparison is a coin flip when both sides are
   equally accurate: with all Triton kernels, long_doc step 9 had 0.4279 vs 0.4231 (+1%). New:
   `test_bf16_engine_not_noisier_than_reference` teacher-forces the 972-token long_doc prompt and
   requires mean_positions max_top50 |bf16 - fp32| of the engine <= that of the phase 1 reference.
   Measured: reference 0.265, engine with torch kernels 0.182, all Triton kernels 0.187, eps x100
   mutant 0.292 (fails, 1.10x; also fails the real-activation kernel test with 524291 vs 345
   fp64-ideal mismatches). The divergence rule keeps |fp32 gap| <= the reference's bf16 error.
Also found while writing 5b: Triton's default FMA contraction merged HF's bf16(a*cos) +
bf16(b*sin) into one fma.rn.bf16x2 (seen in the PTX), skipping a rounding (~9% of outputs off by
1 step), and `/ N` compiled to div.approx.f32. All our kernels now pass enable_fp_fusion=False
and multiply by a host-computed fp32 1/N like torch's mean().

**2026-12-16, sub-step 5c: defaults decided by measurement.** Our Triton kernels stay default:
end-to-end TPOT equal to FlashInfer's fused ops (10.07 vs 10.08 ms), they keep HF's rounding
points (FlashInfer / torch.compile move 27-42% of outputs 1-3 bf16 steps and fail the kernel
criterion), and our QK-Norm+RoPE is the fastest at decode. FlashInfer norm/SiLU is selectable.
torch.compile was compared per op (kernel level), not as a whole-model compile: the latter is
the CUDA-graph alternative and is discussed in sub-step 6. Finding for sub-step 6: removing
launch cost of these ops did not move TPOT, so the decode step is close to GPU-bound; expect a
smaller CUDA-graph gain than the ~1700 launches suggested.

**2026-12-16, sub-step 6: CUDA graph decode.** Implemented with FlashInfer's
BatchDecodeWithPagedKVCacheWrapper (use_cuda_graph) over a paged VIEW of the contiguous cache
(16 positions per page, page table 0,1,2,...); one capture serves every length (checked 1..4096
against single_decode: identical below ~500 positions, <= 2e-3 with split-KV). Position as a GPU
tensor; K/V cache write fused into the Triton QK-Norm+RoPE kernel (positions read on the GPU).
Tests:
- the sub-step 2 criterion "allocator counters unchanged across 100 decode steps" now holds and
  is tested on graph replay (allocation, free, segment and byte counters all unchanged);
- host->device traffic of the graph path is exactly FlashInfer's plan metadata, 4 async copies
  per step (tested); the eager path keeps its "prompt upload only" test unchanged;
- graph decode bit-identical to eager decode below the split-KV threshold (tested); the engine
  vs reference greedy and 972-position accuracy tests now run on the graph path and pass.
Measured gain is small (-0.09 ms, 0.9%): the eager step was already GPU-bound (see BENCHMARKS).
Bugs found and fixed while building it: capture warm-up wrote K/V at position 0 when the input
buffers were not set yet; precompute() rebuilt the RoPE table and left the graph reading freed
memory (now idempotent + address guard); a graph<->cache reference cycle kept ~3.8 GiB alive
until the cycle collector ran (now a weak proxy).
