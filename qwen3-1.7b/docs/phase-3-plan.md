# Phase 3 plan: many requests (paged KV cache + scheduler)

Status: **approved by the user on 2026-12-17**, including the batch-invariance decision (default mode tested with the near-tie rule, opt-in `batch_invariant` mode tested bit-exact).

## 1. What will we do in this phase?

Turn the single-request engine into one that serves many requests at the same time. The KV
cache becomes a pool of fixed-size blocks shared by all requests. A scheduler decides every
step which requests run: decodes and (chunked) prefills are mixed in the same forward pass.
Requests that share a prompt prefix reuse its cached blocks instead of recomputing them.

## 2. Why is it needed?

After phase 2 one request decodes at 100.6 tok/s, and that is the hardware limit for one
request: every step reads all 3.44 GB of weights to produce **one** token. If 16 requests run in
the same step, the weights are still read once, but 16 tokens come out. Weight reading is
shared, so total throughput can grow almost linearly until KV-cache reads and compute start to
dominate.

What the phase 2 engine cannot do:
- **Memory:** the contiguous cache reserves `max_len` positions per request (4096 x 112 KiB =
  448 MiB) whether it uses them or not. With ~3 GiB for KV that is 6 requests, even if each
  needs only 300 tokens. Paging allocates 16 positions at a time: ~1750 blocks, shared by
  whoever needs them.
- **Scheduling:** there is no notion of requests arriving, finishing or waiting; a long prefill
  would stall every running decode.
- **Prefix reuse:** a shared system prompt or chat history is recomputed for every request.

Back-of-the-envelope ceiling (measured 370.2 GB/s, bf16): one decode step for B requests reads
3.44 GB of weights + B x ctx x 112 KiB of KV; ceiling = B / (bytes / 370.2 GB/s).

| Concurrent requests | ctx 300 | ctx 1000 |
|---|---|---|
| 1 | 107 tok/s | 104 tok/s |
| 16 | 1484 tok/s | 1123 tok/s |
| 64 | 4198 tok/s | 2198 tok/s |

Compute is not the limit yet: 64 tokens x 3.4 GFLOP each = 0.22 TFLOP per step, a few ms on
this GPU. We will measure the real compute peak in sub-step 7.

## 3. Options and SOTA

| Topic | Option | Who uses it | Pros | Cons |
|---|---|---|---|---|
| KV memory | Contiguous per request (phase 2) | HF static cache, gpt-fast | simple | reserves max_len per request |
| | **Paged blocks + block table** | **vLLM (PagedAttention), SGLang, TensorRT-LLM (SOTA)** | no fragmentation, sharing | indirection, a block manager |
| Block (page) size | 1 token | SGLang default (radix cache) | token-exact prefix reuse | huge tables, more metadata |
| | **16 tokens** | **vLLM default**, TensorRT-LLM (16/32/64) | good kernel efficiency, small tables | prefix reuse in 16-token steps |
| | 32 / 64 | TensorRT-LLM option | fewer table entries | more waste in the last block |
| Prefix caching | **Chained block hashes** (hash(prev_hash, block tokens)) + LRU free queue | **vLLM V1** | fits a block pool directly, O(blocks) lookup | full blocks only |
| | Radix tree over tokens | **SGLang (RadixAttention)** | token-level matches, tree-aware eviction | tree maintenance, best with page size 1 |
| Scheduling | static batching | old systems | simple | waits for the slowest request |
| | continuous batching, prefill-first | vLLM V0, early TGI | high throughput | prefill stalls decodes (ITL spikes) |
| | **continuous batching + token budget, chunked prefill mixed with decode** | **vLLM V1, SGLang (SOTA)** | stable ITL, full GPU | more complex batch preparation |
| Preemption | **recompute** (drop KV, prefill again later) | **vLLM V1 default** | no CPU memory traffic; prefix cache softens the cost | wasted compute |
| | swap to CPU RAM | vLLM V0 option | keeps work | PCIe traffic, complexity |
| Mixed attention | **decode wrapper + prefill wrapper on one reordered batch** (decodes first) | **vLLM FlashInfer backend** | each kernel tuned for its case | two plans per step |
| | single paged prefill wrapper for all (decode = q_len 1) | simple engines | one plan | slower decode |
| | POD / BatchAttention (one fused kernel for both) | FlashInfer (newer) | one launch, overlap | newer, less battle-tested; measure |
| CUDA graphs | **full graphs for decode-only batches at fixed sizes, padded** | **SGLang, vLLM (FULL_AND_PIECEWISE)** | removes launch cost where it matters | memory + capture time per size |
| | piecewise graphs (attention eager) for mixed batches | vLLM V1 | covers prefill steps too | needs torch.compile splitting |
| Batch invariance | default kernels (result depends on batch size) | vLLM, SGLang default | fastest | same prompt can give different tokens at near-ties |
| | **batch-invariant mode** (fixed-reduction GEMM, attention without batch-dependent split, per-row norms) | vLLM `VLLM_BATCH_INVARIANT=1`, SGLang `--enable-deterministic-inference` (opt-in) | bit-identical results for any batch | slower, reported up to 1.7x+ |

**Measured on this GPU (2026-12-17):** cuBLAS bf16 matmul of one row against our weight shapes
changes 0.1% to 45% of the output elements depending on how many other rows are in the batch
(e.g. down_proj 2048 x 6144: 0.1% at M=2..16, 44.5% at M=32/64). So with default kernels a
request's logits **depend on its batch**, and greedy outputs can differ at near-ties.
FlashInfer 0.7.7 offers `batch_invariant=True` on its prefill and decode wrappers. Our Triton
norm/RoPE/SiLU kernels are already per-row, so they are batch-invariant.

## 4. Our choices and why

- **Paged KV with block size 16.** vLLM's default, supported by every FlashInfer wrapper, and the
  paged view of phase 2 already uses it. One block = 16 positions x 112 KiB = 1.75 MiB over
  all layers. Sub-step 1 measures decode attention at page sizes 1/16/32/64 to confirm.
- **KV pool sized from measured free memory:** like vLLM's profiling run. Load the weights,
  run the largest batch the scheduler allows, read the free memory, then allocate a fraction
  of it. Expected: ~3 GiB = ~28k positions = ~1750 blocks.
- **Prefix caching: chained block hashes (vLLM V1), not a radix tree.** With 16-token blocks,
  both find the same reusable blocks. Hashing plugs straight into the block pool, its free
  queue and its reference counts. A radix tree pays off mainly at page size 1 and with
  tree-shaped eviction. Both are compared in the phase document. Hash: `hashlib.sha256` over
  (parent hash, token ids), from the standard library, so no new dependency.
- **Scheduler = vLLM V1 style token budget.** Each step:
  1. every running request gets its decode token;
  2. waiting or partially prefilled requests fill the rest of the budget with prefill
     chunks;
  3. one forward pass runs on the whole flattened batch.

  The budget is chosen by measurement (TTFT vs ITL trade-off, likely 256-2048 tokens).
  Preemption by recompute (newest request first).
- **Model runner:** flattened `[total_tokens]` batch with `positions`, a `slot_mapping` (where
  each token's K/V goes) and per-request block tables. Our Triton QK kernel already writes
  K/V at GPU-given rows, so it generalizes from positions to slots. Attention: decode wrapper
  + prefill wrapper on a reordered batch (vLLM's FlashInfer backend), with POD/BatchAttention
  measured as alternatives.
- **CUDA graphs** for decode-only steps at batch sizes 1, 2, 4, 8, 16, 24, 32, 48, 64 (padded
  up). Mixed steps run eager: their GPU time is large, so launch overhead matters little.
  Batch size 1 must stay at phase 2 speed.
- **Batch invariance (needs your decision, see section 6):** default mode stays fast and is
  tested with the near-tie rule. An opt-in `EngineConfig.batch_invariant` mode gives
  bit-identical results for any batch and is tested exactly.
- Sampling stays greedy in this phase (phase 4 adds the rest). No new dependency.

## 5. Sub-steps

1. **Paged KV cache + block manager.**
   - Block pool, free queue (LRU-ordered), reference counts, per-request block tables, slot
     mapping.
   - KV pool size from a memory-profiling run.
   - Page-size measurement.
   - The bs=1 engine path runs on the paged cache and must match phase 2 bit for bit and in
     speed.
2. **Batched model runner.**
   - Several requests in one forward: flattened tokens, positions, slot mapping, block tables.
   - FlashInfer decode + prefill wrappers on a reordered batch.
   - QK kernel writes K/V by slot.
   - Test: a batch of N requests against the same requests one by one (near-tie rule).
3. **Scheduler and engine loop.**
   - Request objects and states: waiting, running, preempted, finished.
   - Token budget, chunked prefill mixed with decodes, recompute preemption, freeing blocks.
   - Tests: one-by-one vs all together; a preemption stress test (tiny pool) that finishes
     every request; no leaked blocks.
4. **Prefix caching.**
   - Chained block hashes and the hash -> block map.
   - Cached blocks kept in the free queue until reused (LRU eviction); reference counts on
     hits.
   - Tests: exact hit counts on constructed prompts; eviction order; correctness of outputs
     with hits.
   - Benchmark: TTFT with and without a shared 1000-token prefix.
5. **CUDA graphs for decode batches.**
   - Graphs per batch size with padding, plus the plan inputs for paged decode.
   - Tests: zero allocator calls, graph == eager; bs=1 speed check against phase 2.
6. **Batch-invariant mode** (if approved). `EngineConfig.batch_invariant`:
   - a Triton GEMM with a fixed reduction order (no split-K, the same tiling for every M);
   - FlashInfer `batch_invariant=True`;
   - prefill chunks aligned so a prompt's reductions do not depend on the chunking.

   Test: bit-identical tokens and logits for any batch composition and chunking. Measure the
   cost.
7. **Benchmark, profile, docs.**
   - Load generator: Poisson arrivals or a fixed concurrency of 1, 4, 16, 64.
   - Throughput, TTFT, ITL (p50/p99) and % of the batch ceiling model; nsys profile of a bs=64
     step.
   - `docs/phase-3.md`, demo, questions.

## 6. Success criteria and tolerances (fixed now)

- **Correctness, default mode.** The same prompts run one by one and all together (with
  chunked prefill and mixed batches) produce the same greedy tokens, except at near-ties.
  - The near-tie rule is the phase 2 "engine" rule, with the one-by-one run as reference: a
    divergence counts as a near-tie only if the reference's fp32 top-2 gap is within its own
    bf16 error.
  - The 972-position average-accuracy test against HF fp32 must also hold in batched mode.
- **Correctness, batch-invariant mode.** **Bit-identical** tokens and logits for every request,
  regardless of batch size, batch composition, chunk size, preemption or prefix-cache hits.
- **Prefix cache.**
  - Exact expected hit counts on constructed workloads.
  - TTFT with a 1000-token shared prefix at least 3x lower than without.
  - Outputs with cache hits equal outputs without them: exactly in batch-invariant mode,
    near-tie rule in default mode.
- **Preemption stress test.**
  - Every request finishes with the same output as an unpreempted run (same equality rules).
  - The free block count returns to the total (no leaks).
- **Throughput grows with concurrency.** A table at 1, 4, 16 and 64 concurrent requests with
  throughput, TTFT and ITL p50/p99, and % of the batch ceiling model.
  - Target: >= 10x the bs=1 throughput at 64 concurrent requests.
  - bs=1 decode not slower than phase 2 by more than 2% (>= 98.6 tok/s).
- No OOM anywhere; peak VRAM and the KV pool size reported. Full test suite green.

## 7. Risks and open questions

- **Batch invariance cost.** A fixed-reduction Triton GEMM at M=1 may reach only ~70-90% of
  cuBLAS's GEMV bandwidth. That is why the mode is opt-in and phase 2's default path is
  untouched.
- The mixed prefill+decode attention path has the most moving parts (two wrappers, a reordered
  batch, plans per step). It will be checked against our torch attention on random block
  tables.
- Python scheduler overhead at 64 requests (block tables, hashing) may show up in ITL. If it
  does, measure it with nsys and move hot parts to tensors or vectorize. The CUDA graph freed
  ~4.4 ms of CPU per step in phase 2, which helps here.
- 8 GB VRAM: CUDA graphs for 9 batch sizes plus the KV pool must fit next to the weights.
  Graph memory will be measured and the KV pool sized after capture.

## 8. Change log

**2026-12-17, sub-step 1: the engine switches to the paged cache in sub-step 2, not 1.** Sub-step 1
builds and tests the data structures (block pool, block tables, slots, FlashInfer paged attention
on scattered blocks, pool sizing, page-size measurement). Moving the bs=1 engine path onto the
paged cache needs the new model-runner interface (slots + per-request block tables instead of
start_pos), which sub-step 2 builds for any batch size; doing it twice would be wasted work. The
"bs=1 path matches phase 2" check moves with it, unchanged.

**2026-12-17, sub-step 1: page size 16 confirmed by measurement** (`benchmarks/page_size_bench.py`):
decode attention time is within 6% across page sizes 1/16/32/64 (333-371 GB/s of KV read),
prefill with 8 requests is 1.6x slower at 32/64 (407 vs 259 us), page size 1 needs 16x larger
tables. KV pool: profile run gives 1892 blocks (30,272 positions) at 90% utilization with a
2048-token budget.

Sources consulted for the SOTA column (2026-12-17): vLLM prefix caching design doc
(docs.vllm.ai/en/stable/design/prefix_caching/), vLLM batch invariance docs
(docs.vllm.ai/en/latest/features/batch_invariance/), LLM-42 (arXiv 2601.17768) and Detent
(arXiv 2611.10611) on the cost of deterministic modes, SGLang CUDA graph batch sizes (community
notes), TensorRT-LLM CUDA graph batch size blog.

**2026-12-17, sub-step 2: "same_engine" near-tie rule for batched-vs-alone comparisons (approved by
the user, option A).** 4 requests run together with 100-token prefill chunks diverged from the
same requests run alone at chat_thinking step 83: the two candidates were 1 bf16 step apart, the
fp32 gap (0.2303) exceeded the ALONE run's bf16 error (0.2226) by 3%, so the phase 2 "engine"
rule said "not a near-tie". Cause: cuBLAS picks GEMM kernels for M = 3-4 instead of GEMV, which
rounds a few elements differently (plan section 3, measured), and 83 steps accumulate this.
Evidence it is not a bug: teacher-forced over the same 200 decode positions, batched mean error
vs HF fp32 0.2337, alone 0.2339, phase 1 reference 0.2847 (max 0.7355 / 0.7355 / 0.7088).
New rule for comparisons between two runs of the SAME engine (batched vs alone; later chunked
vs whole, preempted vs not, cache hit vs miss): accepted if |fp32 gap| <= the bf16 error of
EITHER side, because neither side is the trusted one (the "engine" rule's reference-only budget
exists because its reference is a different, trusted model). Engine-vs-phase-2 comparisons keep
the "engine" rule. Guard: a new teacher-forced DECODE accuracy test inside a batch (mean error
not above the phase 1 reference's on the same positions) next to the prefill one. Mutant check:
decode tokens given RoPE position +1 passed EVERY token comparison (both sides carried the bug;
greedy output barely moved over 50 tokens) and was caught only by the decode accuracy test
(0.2946 vs reference 0.2803).

**2026-12-17, sub-step 3: scheduler done as planned.** vLLM V1 policy: running requests first
(oldest first), preempt the newest by recompute when blocks run out, admit waiting requests
FCFS only in steps without preemption. A request's progress is one number (num_computed) over
prompt + generated tokens, so prefill, chunked prefill, decode and recompute are one code path.
Requests that could not fit even alone in the pool are rejected at add() (they would wait
forever). Tests: scheduler unit tests incl. a random-workload invariant test (5 seeds, 42-95
preemptions each), engine tests with staggered arrivals (budget 256) and a preemption stress test
(all 8 identical or same_engine near-tie); mutant "num_computed not reset on preemption" caught
by both levels.

**2026-12-17, sub-step 4: prefix caching done as planned** (chained sha256 block hashes, LRU via
the free queue, hits looked up at admission, full blocks registered as they fill, the last token
always recomputed). Sub-step 3's scheduler policy tests now set enable_prefix_caching=False:
their requests share token ids, so with caching they would test cache hits instead of the
policy (the policy is unchanged). The random invariant test was strengthened rather than kept:
"blocks held == blocks taken" assumed no sharing; it now checks that every block's ref_cnt
equals the number of running requests holding it, and runs with caching on and off.

**2026-12-18, sub-step 5: decode CUDA graphs done.** Sizes 1,2,4,8,16,24,32,48,64, captured
largest first into one pool at engine start; padded rows use token 0 / position 0 / slot 0
(the null block). Mixed and prefill steps stay eager. Two findings changed the memory
accounting: (1) the profile run measured allocated instead of reserved bytes and left < 2 MiB of
slack, so the profiled-pool test failed when graphs existed in the process; it now measures the
growth of reserved memory and takes "in use" from the driver; (2) the engine profiles with the
real ModelRunner (its workspaces count) and holds back the measured graph memory (304 MiB). The
result is conservative (85.7% peak at util 0.9); tightening it is left open. The phase 2
contiguous path stays: phase 2 tests and the profiler still use it.

**2026-12-18, sub-step 6: FlashInfer's batch-invariant mode does not run on this GPU.**
Measured: `mm_bf16(..., batch_invariant=True)` and the attention wrappers with
`batch_invariant=True` raise `BatchInvariantUnsupportedError` ("the limit is SM100 / SM103 /
SM107"); the plan had assumed sm_120 support without checking it. Options shown to the user:
(A) our own Triton GEMM and Triton paged attention, both with a fixed reduction order;
(B) FlashInfer's regular kernels with a fixed KV split (decode batch-invariant, but prefill
tiling depends on query lengths, so not chunking- or prefill/decode-invariant); (C) skip the
sub-step. **The user chose A.** With one attention kernel for prefill and decode, a token's
result also stops depending on whether it is computed in a prefill chunk or a decode step, so
the "aligned prefill chunks" item is no longer needed.

**2026-12-18, sub-step 6 done (option A).** Triton GEMM with one K reduction chain; two tile
configurations (M <= 64 and M > 64) because all tile shapes compute the same bits (measured on 11
configurations, tested on the two used); a split-K mutant is caught. Triton paged attention:
fixed 64-key chunks from position 0, one kernel for prefill and decode, used in the eager and
graph paths. Tests: every request bit-identical (tokens and logits) to running alone with
staggered arrivals, preemption, prefix-cache hits, and teacher-forced prefill = chunked = one
token per step; accuracy better than the reference. Cost: 0-5% except one long request
(+26% at 8192 context, no split-KV). A fixed-position split-KV (chunk boundaries at absolute
positions, merged in a fixed order) would remove that and stay invariant; left open.

**2026-12-18, sub-step 7: benchmark, profile, docs.** Fixed-concurrency closed-loop load
(`benchmarks/serving_bench.py`) instead of Poisson arrivals: at a fixed C the batch size is
known, which is what the "throughput vs concurrency" criterion asks for. Added a per-step
breakdown (decode-only vs steps with prefill) after the first run showed 45.8% of the ceiling at
C=64; it showed decode steps at 89-94% of their ceiling, a prefill-heavy workload and KV capacity
preemptions. Token budget 512 measured as an alternative (ITL p99 177.5 -> 55.5 ms, throughput
+3%); the default stays 2048 for now (open question in docs/phase-3.md). nsys profile of a B=64
step: GEMMs + attention 97.5% of GPU time at 91.0% of the roofline.

## 9. Progress and handoff

**2026-12-18: phase 3 is COMPLETE** (last commit: "serving benchmark, B=64 profile, docs and
demo"). The phase-end protocol is done: `docs/phase-3.md`, `docs/BENCHMARKS.md` "Phase 3
result", demo `scripts/demo_phase3.py`, glossary, README status, `requirements.lock` checked
(unchanged: nothing was installed in phase 3), full suite green (309 tests). The 5
comprehension questions were asked and their answers shown.

**Next:** phase 4 (sampling and structured output), only when the user says "Faz 4'e başla";
it starts with `docs/phase-4-plan.md` and waits for approval.

Open items carried forward (details in `docs/phase-3.md`, "Open questions"):
- token budget 2048 vs 512 (512: ITL p99 177.5 -> 55.5 ms at C=64; long single prompts not
  measured yet);
- conservative KV pool sizing (~300 MiB unused at util 0.9);
- no split-KV in the batch-invariant attention (+26% for one 8192-token request);
- the phase 2 contiguous path still exists (phase 2 tests and profiler use it).

Practical notes for the next session:
- `uv pip freeze` must be run as `uv pip freeze --python .venv/bin/python`: the shell has
  another project's VIRTUAL_ENV set.
- Benchmarks: check `cat /sys/class/power_supply/ADP0/online` (1 = AC) first; one bench per
  command; GEMM benchmarks must rotate weight copies (32 MiB L2 otherwise inflates results).
