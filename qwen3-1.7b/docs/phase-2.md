# Phase 2: Single-user speed

## Summary (3 sentences)

We turned the phase 1 reference model into a fast batch-size-1 engine in six measured steps:
a KV cache, static memory, fused weight matrices, FlashInfer attention, our own fused Triton
kernels, and a CUDA graph for the decode step. Decode went from ~60 tok/s (phase 1, no cache) to
**100.6 tok/s = 93.8% of the 107.3 tok/s bandwidth ceiling** (972-token prompt: 97.9 tok/s, 94.1%),
faster than HF with static cache + torch.compile (91.9 tok/s). A per-kernel profile shows that
97% of a decode step is now reading the weights at 97% of the measured bandwidth; the remaining
gap is 0.6 ms per token.

## Problem: what was missing before this phase?

The phase 1 model was correct but recomputed the whole sequence for every new token: at 1000
tokens of context one step took 191.6 ms (5.2 tok/s). Even at a tiny context it reached only
~56% of the ceiling, because one decode step launched ~1680 small GPU kernels, allocated ~1900
temporary tensors and computed attention with plain matmul + softmax. The GPU was waiting for
Python and for many tiny kernels instead of streaming weights.

## Idea: how did we solve it?

**The ceiling.** At batch size 1, every decode step must read all 3.441 GB of weights once.
At the measured 370.2 GB/s that takes 9.30 ms: no engine can produce more than ~107 tok/s on
this GPU. Every optimization in this phase removes something that is *not* the weight read.

```
phase 1 step (ctx 87), ~16.5 ms           phase 2 step, 9.94 ms
|== weights 9.3 ==|== recompute, ==|      |======== weights 9.57 ========|.|
                  | small kernels, |                                      ^ 0.32 small kernels
                  | Python, allocs |                                        + ~0.05 idle
```

Six ideas, one sub-step each:

1. **KV cache**: keep every token's K and V; a decode step computes only the new token.
   Prefill (all prompt tokens at once, compute-heavy) and decode (one token, memory-bound) split.
   ```
   cache k/v [layers, 4096 positions, 8 kv heads, 128]   4096 x 112 KiB = 448 MiB, allocated once
   prefill:  positions 0..22 written     decode t: position 23+t written, attends to 0..23+t
   ```
2. **Static memory**: nothing per step that can be done once (RoPE table precomputed, next
   token stays on the GPU, no per-step mask, GQA without copying K/V).
3. **Weight fusion**: q, k, v weights concatenated into one matrix, gate and up into one: 3 + 2
   GEMVs become 1 + 1, and larger GEMVs run closer to the roofline (qkv 90% vs k/v 79%).
4. **FlashInfer attention**: tuned prefill and decode kernels instead of materializing the
   [heads, T, T] score matrix.
5. **Fused small ops (our Triton kernels)**: residual-add + RMSNorm (~7 kernels -> 1, twice per
   layer), QK-Norm + RoPE (~12 -> 1, now also writes K/V into the cache), SiLU x mul (2 -> 1).
   Each kernel reproduces HF's bf16 rounding points (fp32 math, round where HF rounds, no FMA
   contraction), so it is as accurate as eager torch.
6. **CUDA graph decode**: record one whole decode step once (287 kernels) and replay it with a
   single launch per token. Everything that changes between steps lives on the GPU at a fixed
   address: the input token (written by the graph's own argmax), the position (incremented by
   the graph), and the attention length (FlashInfer's fixed metadata buffers, refilled by
   `plan()` on the CPU while the previous step still runs).
   ```
   CPU  |replay i|plan i+1|.......wait for token.......|replay i+1|plan i+2|....
   GPU           |============= step i (9.9 ms) =======|============= step i+1 ====
   ```

## Alternatives and SOTA

| Topic | Option | Who uses it | Our use |
|---|---|---|---|
| KV cache layout | **Contiguous per sequence** | gpt-fast, HF static cache | **chosen** (one request; paging is phase 3) |
| | Paged blocks | vLLM, SGLang (SOTA for serving) | phase 3; already used as a *view* for the graph decode |
| Attention kernel | our matmul + softmax | phase 1 reference | kept as `attention_backend="torch"` (fp32 tests) |
| | `F.scaled_dot_product_attention` | HF sdpa, gpt-fast | not used |
| | **FlashInfer** prefill/decode | vLLM, SGLang (SOTA on sm_120) | **chosen**: -2.25 ms/token |
| | FlashAttention-3/4 | Hopper / sm_100 only | does not run on sm_120 |
| Small-op fusion | `torch.compile` | vLLM V1, gpt-fast | measured: same speed, but 27-42% of outputs 1-3 bf16 steps off HF |
| | FlashInfer fused ops | SGLang, vLLM | measured: same speed, same accuracy trade-off; QK op slower |
| | **Hand-written Triton** | SGLang, Liger, unsloth | **chosen**: fastest at decode and HF-exact rounding |
| CPU overhead | **Own CUDA graph capture** | vLLM, SGLang (SOTA) | **chosen** (reusable for phase 3's batch sizes) |
| | `torch.compile(mode="reduce-overhead")` | gpt-fast, HF compiled | not used: less control |
| Weight layout | **Fused qkv / gate_up** | vLLM, SGLang | **chosen**: -0.5 ms/token |

Today's SOTA for bs=1 decode is exactly this combination (attention library + fused small ops
+ whole-step CUDA graph + fused projections); beyond it, only fewer bytes (quantization,
phase 6) or more tokens per weight read (speculative decoding, phase 7) help.

## Decisions we made and why

- **The phase 1 model stays as the reference path** (`build_model(..., engine=None)`). Every
  optimization is a flag in `EngineConfig`, so any of them can be switched off for an A/B
  measurement or a correctness comparison.
- **Contributions measured with interleaved A/B runs**: separate runs drift by up to 0.3 ms;
  running A, B, A, B in one session shows the real effect (e.g. weight fusion looked slower in
  separate runs but is -0.5 ms in A/B).
- **Correctness criteria (plan section 8):**
  - "Zero allocator calls per decode step" is only achievable with a graph. It moved from
    sub-step 2 to sub-step 6, unchanged, and passes there.
  - FlashInfer is compared against an fp32 reference (as in phase 0) and must also be no
    less accurate than our bf16 path.
  - Fused kernels round differently from eager torch (different fp32 summation order).
    Every element must stay within 2 bf16 steps, and the kernel must be no less accurate than
    torch against an fp64 ideal. Measured: Triton 582 mismatches vs torch 655 in 111M elements.
  - Engine-vs-reference greedy divergences are accepted only at near-ties measured by the
    *reference's* own error. On top of that, a 972-position average-accuracy test against
    HF fp32 checks that the engine is not noisier than the reference: 0.187 vs 0.265.
    Each rule was checked with a mutant (eps x100), which fails.
- **Triton kernels compile with `enable_fp_fusion=False`**: Triton fused `a*cos + b*sin` into
  one FMA (seen in the PTX), which skips a bf16 rounding HF does and changed 9% of outputs.
- **Defaults stay our Triton kernels** after the 5c comparison: equal speed to FlashInfer's
  fused ops end to end, and they keep HF's rounding.
- **Graph-capable attention**: `single_decode_with_kv_cache` takes a growing cache slice, which a
  graph cannot record. FlashInfer's `BatchDecodeWithPagedKVCacheWrapper(use_cuda_graph=True)`
  over a *paged view* of our contiguous cache (page p = positions 16p..16p+15) has fixed
  buffers, so one capture serves every length. Its CUDA-core variant was fastest in graph
  replay at short and medium contexts.
- **K/V cache write fused into the QK kernel**: the first graph version wrote K/V with
  `index_copy_` (56 extra kernels per step) and was no faster than eager.

## Code tour: which file does what?

| File | Role |
|---|---|
| `qengine/config.py` | `EngineConfig`: one flag per optimization (`fuse_weights`, `attention_backend`, `norm_backend`, `qk_norm_rope_backend`, `act_backend`, `cuda_graph`) |
| `qengine/cache/kv_cache.py` | contiguous K/V cache, FlashInfer prefill/decode calls, paged view + `plan_decode` for the graph |
| `qengine/kernels/add_rmsnorm.py` | our Triton fused residual-add + RMSNorm |
| `qengine/kernels/qk_norm_rope.py` | our Triton QK-Norm + RoPE, optionally writing K/V into the cache |
| `qengine/kernels/silu_mul.py` | our Triton SiLU(gate) x up |
| `qengine/model/qwen3.py` | model; `forward_residual` path for the engine, unchanged reference path |
| `qengine/model/loader.py` | loads and packs q/k/v and gate/up shards into fused matrices |
| `qengine/engine/generate.py` | prefill + decode loop (eager or graph replay), `on_token` for streaming |
| `qengine/engine/cuda_graph.py` | `DecodeGraph`: capture, plan, replay, address guard |
| `qengine/model/compare.py` | near-tie verdicts, HF fp32 top-k for the accuracy test |
| `benchmarks/engine_bench.py` | TTFT / TPOT / % of ceiling, `--disable` / `--set` for A/B |
| `benchmarks/fused_kernels_bench.py` | op-level comparison of torch / compile / Triton / FlashInfer |
| `scripts/profile_decode.py` | nsys recording, per-step and per-kernel tables |
| `scripts/demo_phase2.py` | streaming chat + graph vs eager speed |

**Fused add + RMSNorm** (`kernels/add_rmsnorm.py`): one thread block per token. The whole
2048-wide row stays in registers, so the sum of squares needs no second pass. The casts are
placed exactly where HF rounds:

```python
h = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)   # bf16 residual, as torch's `+`
tl.store(res_ptr + row * stride_res + cols, h, mask=mask) # new residual written in place
var = tl.sum(hf * hf, axis=0) * inv_n                     # torch mean = sum * fp32(1/N)
normed = (hf * tl.rsqrt(var + eps)).to(x.dtype)           # cast first ...
y = (w.to(tl.float32) * normed.to(tl.float32)).to(x.dtype)  # ... then the weight (HF order)
```

**QK-Norm + RoPE with cache write** (`kernels/qk_norm_rope.py`): grid = (tokens, heads). Each
program normalizes and rotates one head in place. With `WRITE_KV`, K heads also store their
rotated row, and V heads copy theirs, to cache row `positions[t]`. The positions are read on the
GPU, which is what lets a captured graph write to a new row every step.

**Graph capture** (`engine/cuda_graph.py`):

```python
self.kv_cache.plan_decode(seq_len, self.scale)   # FlashInfer metadata into fixed buffers
# warm-up on a side stream (cuBLAS handles, Triton compilation must not happen in capture);
# ids/pos already hold the REAL next input, else warm-up writes K/V at a wrong position
...
with torch.cuda.graph(self.graph):
    self.logits = self._step()   # forward -> argmax into self.ids -> self.pos += 1
```

**Per-step plan** (`cache/kv_cache.py`): the only host-to-device traffic of a graph step is
4 small copies of FlashInfer metadata (page table indptr, indices, last page length). One plan
serves all 28 layers:

```python
n = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE           # pages covering positions 0..seq_len-1
self.decode_wrapper.plan(torch.tensor([0, n]), self._indices_host[:n],
                         torch.tensor([seq_len - (n - 1) * PAGE_SIZE]), ...)
```

## How the pieces interact

```
generate(prompt)
 ├─ step 0  PREFILL (eager, length varies)
 │    embed -> 28 x [ add_rmsnorm -> qkv GEMV -> qk_norm_rope(+K/V write) -> FlashInfer prefill
 │                    -> o GEMV -> add_rmsnorm -> gate_up GEMV -> silu_mul -> down GEMV ]
 │    -> final add_rmsnorm -> lm_head (last token only) -> argmax  => token 0 (TTFT)
 ├─ step 1  capture DecodeGraph once (plan, warm-up, record), then:
 └─ step k  host: plan(len) for step k was done during step k-1
            graph.replay():  cos/sin gather at GPU pos -> same 28 layers with FlashInfer paged
                             decode (+ split-KV merge) -> lm_head -> argmax into ids -> pos += 1
            host: plan(len+1) for the next step, then int(ids) (wait) -> EOS? -> stream token
```

## Measurements (before/after table)

23-token chat prompt, 128 new tokens, median of 5 after 3 warmups, AC power, balanced profile.

| Sub-step | TTFT | TPOT | Decode tok/s | % of ceiling | Gain (A/B where measured) |
|---|---|---|---|---|---|
| Phase 1 (no cache) | - | ~16-17 ms | ~60 | ~56% | |
| 1. KV cache | 16.12 ms | 15.21 ms | 65.8 | 61.3% | cache: decode no longer grows with context |
| 2. Static memory | 16.72 ms | 14.15 ms | 70.7 | 65.9% | -1.06 ms (sequential) |
| 3. Fused qkv / gate_up | 16.70 ms | 14.46 ms | 69.2 | 64.5% | -0.5 ms (A/B; this run drifted) |
| 4. FlashInfer attention | 12.56 ms | 11.75 ms | 85.1 | 79.4% | -2.25 ms (A/B) |
| 5a. Triton add + RMSNorm | 11.99 ms | 11.23 ms | 89.0 | 83.0% | -0.8 ms (A/B) |
| 5b. Triton QK-Norm+RoPE, SiLU x mul | 10.77 ms | 10.06 ms | 99.4 | 92.6% | -1.14 ms (A/B) |
| 6. CUDA graph decode | 10.74 ms | **9.94 ms** | **100.6** | **93.8%** | -0.09 ms (A/B) |
| HF eager (phase 0) | | | 69.3 | 64.6% | |
| HF static cache + torch.compile (phase 0) | | | 91.9 | 85.7% | |

972-token prompt: TPOT 10.21 ms = 97.9 tok/s = 94.1% of its ceiling (104.0); TTFT 86 ms (phase 1:
191.6 ms per step at 1000 context). Peak VRAM 3.81 GiB (weights 3.2 GiB + KV cache 448 MiB +
FlashInfer workspace 128 MiB).

**Why the CUDA graph gained only 0.9%.** After sub-step 5 an eager step has 257 kernels. The CPU
enqueues them in 4.5 ms while the GPU needs 9.8 ms, so the CPU is always ahead and the GPU never
waits. The graph cuts CPU time per step 55x (4.5 -> 0.08 ms). That matters from phase 3 on,
when the same CPU also runs the scheduler and the API server.

**Where one step's time goes now** (nsys, graph decode; full table in BENCHMARKS.md):

| op | time/step | share | % of roofline |
|---|---|---|---|
| 113 GEMVs (gate_up, down, lm_head, qkv, o) | 9.57 ms | 96.7% | 97.1% |
| attention + merge (FlashInfer) | 0.20 ms | 2.0% | |
| our 3 Triton kernels (113 launches) | 0.11 ms | 1.1% | |
| other (rope gather, argmax, pos) | 0.01 ms | 0.1% | |

## Try it yourself

```bash
cd qwen3-1.7b
cat /sys/class/power_supply/ADP0/online      # 1 = on AC; on battery decode is ~40% slower
uv run python scripts/demo_phase2.py          # streaming chat + graph vs eager speed table
uv run python scripts/demo_phase2.py --prompt "Türkiye'nin başkenti neresi?" --no-speed
uv run python benchmarks/engine_bench.py --label try                     # standard benchmark
uv run python benchmarks/engine_bench.py --label try_eager --disable cuda_graph
uv run python benchmarks/engine_bench.py --label try_torch --set norm_backend=torch
uv run python scripts/profile_decode.py record && uv run python scripts/profile_decode.py kernels
uv run pytest                                  # 197 tests
```

## Open questions / known limitations

- **Batch size 1 only.** The graph is captured for one token. Phase 3 needs graphs for
  several batch sizes, padded, and the real paged cache instead of a paged view.
- **Our QK-Norm+RoPE kernel is slow at prefill.** It uses one warp per (token, head): 24.6 µs
  at T=972, vs 12.5 µs for torch.compile. That costs ~0.3 ms of TTFT on long prompts. A
  multi-head-per-program variant would fix it.
- **Remaining gap to the ceiling (0.62 ms/token).**
  - ~0.27 ms: cuBLAS GEMV efficiency. down_proj and o_proj run at 92-94%.
  - ~0.32 ms: the 170 small kernels.
  - The rest: idle time at the per-step sync.

  A custom GEMV or a fused attention+o_proj could shave part of it. Quantization (phase 6)
  changes the picture more.
- **plan() runs on the CPU every step** (~50 µs + 4 copies), now overlapped with the GPU. A
  persistent or GPU-side plan would remove it entirely.
- **Split-KV makes long-context graph and eager outputs differ slightly.** Above ~500
  positions, FlashInfer splits the KV differently in its batch and single decode kernels: up
  to 2e-3 difference, within the engine near-tie rule.
- **Streaming** in the demo re-decodes the whole answer per token; a proper incremental
  detokenizer is phase 4.
