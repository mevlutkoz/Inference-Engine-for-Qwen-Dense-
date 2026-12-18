# Phase 3: Many requests (paged KV, scheduler, prefix caching)

## Summary (3 sentences)

The engine now serves many requests at once: KV memory is split into 16-token blocks shared
through a pool, a scheduler mixes chunked prefills with decodes under a token budget, preempts
when memory runs out and reuses the K/V of shared prompt prefixes. At 64 concurrent requests it
produces 18.3x the tokens per second of one request (1782 vs 97.4 tok/s), decode steps run at
89-94% of the bandwidth ceiling at every concurrency, and a 1000-token shared prefix makes TTFT
7.2x lower. An opt-in batch-invariant mode, built from two Triton kernels of our own, makes
every request's tokens and logits bit-identical to running it alone, at 0-5% cost.

## Problem: what was missing before this phase?

Phase 2 was fast for ONE request: 100.6 tok/s, 93.8% of the ceiling. But:

- **One request at a time.** A decode step reads all 3.4 GB of weights to produce one token.
  64 requests could share that read (64 tokens per read), but the engine had no way to batch.
- **Contiguous KV per request.** The phase 2 cache reserved `max_len` positions for a request
  up front. For many requests of unknown length that wastes most of the memory.
- **No scheduler.** Who runs this step, what happens when a 1000-token prompt arrives while
  others decode, what happens when memory is full: nothing decided that.
- **Repeated prompts recomputed.** A chat system prompt or a document asked about many times was
  prefilled again for every request.

## Idea: how did we solve it?

**Paged KV cache** (like virtual memory pages). One big pool of blocks; each holds K and V of
16 positions for all 28 layers (1.75 MiB). A request owns a list of block ids, its *block
table*; position p lives in block `table[p // 16]` at offset `p % 16`.

```
pool (1313 blocks = 21,008 positions, 2.24 GiB, sized by a profile run)
 ┌────┬────┬────┬────┬────┬────┬────┬────┬────┐
 │ 0  │ 7  │ 3  │ 12 │ 5  │ 9  │ .. │    │    │   block 0 = null block (padding only)
 └────┴────┴────┴────┴────┴────┴────┴────┴────┘
 request A (40 positions): table [7, 3, 12]   slot of position 37 = 12*16 + 5
 request B (16 positions): table [5]          blocks need not be contiguous
```

No memory is reserved for tokens that do not exist yet; a request takes one more block every
16 tokens. Freed blocks go to the tail of a free queue, so the least recently used block is
reused first.

**Scheduler with a token budget** (vLLM V1 policy). Every step:

```
budget = 2048 tokens
1. running requests first (oldest first): each takes min(pending tokens, budget)
     decode -> 1 token, unfinished prompt -> a chunk           (chunked prefill)
     no free block? preempt the NEWEST running request (free its blocks, recompute later)
2. if nobody was preempted: admit waiting requests, first come first served,
     after looking up their prompt blocks in the prefix cache
3. one forward pass over everything scheduled (a mixed batch)
```

**Prefix caching with chained block hashes.** A full block's key is
`sha256(parent block's key, the block's 16 token ids)`. The chain makes the key depend on the
whole prefix, because a block's K/V depends on every token before it. A new request looks up
its leading blocks; hits are shared (reference count +1), not copied.

```
A: [sys prompt 0..15][doc 16..31][doc 32..47][question A]
B: [sys prompt 0..15][doc 16..31][doc 32..47][question B]
    h1=H(-,t0..15)    h2=H(h1,..)  h3=H(h2,..)    -> B finds h1, h2, h3: computes only its question
```

**CUDA graphs for decode batches.** A decode-only step of R <= 64 requests replays a graph
captured for the next size up from {1, 2, 4, 8, 16, 24, 32, 48, 64}. The extra rows are padding
that writes to and reads from the null block.

**Batch-invariant mode.** cuBLAS and FlashInfer pick different kernels and reduction splits for
different batch shapes, so a request's logits change slightly with its neighbours. Our Triton
GEMM sums K in one fixed chain, and our Triton attention walks every token's keys in fixed
64-key chunks. A token's result then depends only on its own inputs.

## Alternatives and SOTA

| problem | option | who uses it | pros | cons | ours |
|---|---|---|---|---|---|
| KV layout | contiguous per request | phase 2, HF static cache | simple, fastest kernels | reserves max_len per request | |
| | **paged blocks** | vLLM, SGLang, TensorRT-LLM (SOTA) | no fragmentation, sharing | page tables, gather | ✓ (16 tokens) |
| prefix reuse | **chained block hash** | vLLM V1 | O(1) lookup per block, simple | block granularity | ✓ |
| | radix tree | SGLang | token granularity, tree eviction | more complex structure | |
| scheduling | static batches | HF generate | simple | idle slots, prefill stalls decode | |
| | **continuous batching + chunked prefill, token budget** | vLLM V1, SGLang (SOTA) | no stalls, steady ITL | budget tuning | ✓ |
| out of memory | swap to CPU | vLLM V0 | keeps work | PCIe traffic | |
| | **recompute** | vLLM V1 default | simple, no host memory | recompute cost | ✓ |
| batch invariance | default kernels | vLLM/SGLang default | fastest | near-ties can flip | default |
| | **fixed-reduction kernels (opt-in)** | vLLM `VLLM_BATCH_INVARIANT`, SGLang deterministic mode, FlashInfer `batch_invariant=True` (SM100+ only) | bit-identical | slower kernels | ✓ our Triton |

## Decisions we made and why

- **Block size 16**, measured (`page_size_bench`): decode attention time nearly flat over page
  sizes, prefill slower at 32/64, and smaller blocks waste less of a request's last block.
- **KV pool sized by a profile run**, not guessed: run the worst step (a full-budget prefill next
  to decodes) with the real runner, measure reserved memory, hold back the measured graph memory
  (304 MiB), give the rest of `total x 0.9` to the pool. A first version measured *allocated*
  memory and overshot the 90% limit (91.9%); the fix is in sub-step 5.
- **Recompute on preemption, newest first, no admission in a step that preempted.** This is
  vLLM V1's policy: the oldest requests keep making progress.
- **The last prompt token is never taken from the cache.** Its logits choose the first output
  token, so at least one token is always computed.
- **Default mode correctness rule `same_engine`** (approved): two runs of our engine may differ
  only where the fp32 top-2 gap is within the larger of the two runs' bf16 errors. It is guarded
  by teacher-forced accuracy tests (972 prefill positions and 199 decode positions), which caught
  a RoPE mutant that every token comparison missed.
- **Batch-invariant mode with our own kernels** (option A, chosen by the user after FlashInfer's
  batch-invariant classes refused sm_120). Two GEMM tile configurations are used (decode, prefill)
  because all 11 tile shapes measured compute the same bits; a test keeps checking this.

## Code tour: which file does what?

**`qengine/cache/block_pool.py`**: `KVBlock`, a doubly linked `FreeBlockQueue` (O(1) removal from
the middle when a cached block is hit), and `BlockPool`: allocate, free, LRU eviction, and the
prefix map `hash -> block`.

```python
def allocate(self, n: int) -> list[KVBlock]:
    # Check first, so a failed request takes nothing (no half-done allocation to undo).
    if n > self.num_free:
        raise RuntimeError(f"out of KV blocks: need {n}, free {self.num_free}")
    out = []
    for _ in range(n):
        b = self.free_queue.popleft()  # head = free for the longest time (LRU)
        self._evict(b)                 # its cached K/V stops being findable
        b.ref_cnt = 1
        out.append(b)
    return out
```

**`qengine/cache/paged_kv_cache.py`**:
- `PagedKVCache`: `k, v` of shape `[layers, blocks, 16, kv_heads, head_dim]`, viewed per layer as
  pages (for attention) or as flat slots (for writing).
- `SequenceBlocks`: one request's block table and slot mapping.
- `page_table_arrays`: the CSR form FlashInfer reads.
- `profile_num_blocks` / `kv_budget`: the memory sizing.

**`qengine/engine/model_runner.py`**: turns `[StepRequest(seq, tokens, start)]` into one forward.
Decodes go first in the flat batch, then prefill chunks. One pinned host buffer and one async
copy per step carry ids, positions, slots and logit rows, guarded by a CUDA event. FlashInfer's
decode and prefill wrappers each fill their slice of one output tensor. Decode-only steps
replay a graph (`_DecodeGraph`, `capture_all`, `_graph_forward`):

```python
h[:3 * B] = torch.tensor(ids + pad + pos + pad + slots + pad)  # padded rows: token 0, pos 0, slot 0
g.inputs.view(-1).copy_(h[:3 * B], non_blocking=True)
self._plan_graph(g, tables, lens)       # padded requests attend over [null block]
g.graph.replay()
return g.logits[:R]
```

**`qengine/engine/scheduler.py`**: `schedule()` (running first, preemption, admission with
prefix lookup; see Idea) and `update()` (advance, sample, register newly filled blocks, finish).
**`qengine/engine/request.py`**: `Request` keeps `token_ids` (prompt + output) and
`num_computed`; everything else is derived from those two. That is why a preempted request can
resume: set `num_computed = 0` and it is a prefill again.
**`qengine/engine/llm_engine.py`**: `LLMEngine` sizes the pool, captures graphs, and `step()` runs
schedule, forward, argmax, update.

**`qengine/kernels/bi_matmul.py`** and **`bi_attention.py`**: the batch-invariant kernels.

```python
for _ in range(0, K, BLOCK_K):                  # GEMM: one chain over K, never split
    acc = tl.dot(a, tl.trans(b), acc)
...
for c in range(0, last_pos + 1, BLOCK_N):       # attention: fixed 64-key chunks from 0
    s = tl.where(keys[None, :] <= pos[:, None], tl.dot(q, tl.trans(k)) * scale_log2, -inf)
    m_new = tl.maximum(m, tl.max(s, 1)); alpha = tl.exp2(m - m_new); p = tl.exp2(s - m_new[:, None])
    l = l * alpha + tl.sum(p, 1); acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v); m = m_new
```

**`qengine/model/layers/bi_linear.py`**: switches every `nn.Linear` and the LM head to
`bi_matmul`. The parameters stay the same; only the class changes.

**Benchmarks and scripts**: `page_size_bench`, `batch_decode_bench`, `prefix_cache_bench`,
`bi_matmul_bench`, `batch_invariant_bench`, `serving_bench`; `scripts/profile_batch.py`
(nsys, B=64); `scripts/demo_phase3.py`.

## How the pieces interact

```
add_request ──> waiting queue
                  │  schedule(): lookup prefix hits ──> BlockPool (hash map, free queue, ref counts)
                  ▼
LLMEngine.step ── SchedulerOutput [(req, n tokens)] ──> ModelRunner.forward
                                                          │ decode-only, R <= 64?
                                                          ├─ yes: copy inputs, plan, replay graph B
                                                          └─ no: flat batch, plan decode+prefill wrappers
                                                          ▼
                                          Qwen3 (28 layers; K/V written at slot_mapping,
                                                 attention reads pages through block tables)
                                                          ▼
               argmax ──> update(): num_computed += n, append token, register full blocks,
                                    finished? free blocks (cached blocks stay findable)
```

## Measurements (before/after table)

All on AC power, median of >= 5 runs; details in `docs/BENCHMARKS.md`.

| measurement | before (phase 2) | after (phase 3) |
|---|---|---|
| decode, 1 request | 100.6 tok/s | 99.7 tok/s (graph runner, >= 98.6 target) |
| decode, 64 requests, short context | not possible | 4976 tok/s = 49x (86.6% of the batch ceiling) |
| serving, 64 concurrent (closed loop, ~300-token prompts) | not possible | 1782 tok/s = **18.3x** C=1 (target 10x) |
| decode steps vs their bandwidth ceiling (C = 1, 4, 16, 64) | 93.8% (bs=1) | 93.0 / 91.3 / 89.1 / 93.6% |
| TTFT, 1030-token prompt with a 1006-token cached prefix | 88.6 ms | **12.4 ms** (7.2x, target 3x) |
| B=64 step, GEMMs + attention vs roofline (nsys) | | 91.0% (97.5% of GPU time) |
| KV capacity at util 0.9 | one contiguous cache | 1313 blocks = 21,008 positions |
| accuracy, 972 teacher-forced positions (reference 0.2651) | | 0.1901 default, 0.1804 batch-invariant |
| batch-invariant cost (decode / prefill / one 8k-context request) | | ~0% / +5% / +26% |
| tests | 256 | 309 + new serving/profile tooling |

## Try it yourself

```
cd qwen3-1.7b
uv run python scripts/demo_phase3.py                     # 8 questions together, prefix cache, batched vs alone
uv run python scripts/demo_phase3.py --batch-invariant   # the same, bit-identical to alone (8/8)
uv run python benchmarks/serving_bench.py                # throughput / TTFT / ITL at 1, 4, 16, 64 (~5 min)
uv run python benchmarks/serving_bench.py --max-batched-tokens 512 --concurrency 16,64
uv run python benchmarks/prefix_cache_bench.py           # TTFT with and without the cache
uv run python scripts/profile_batch.py record && uv run python scripts/profile_batch.py kernels
uv run pytest -q                                         # 309 tests, ~2.5 min
```

## Open questions / known limitations

- **Token budget 2048 vs 512.** On the serving workload 512 cut ITL p99 from 177.5 to 55.5 ms at
  C=64, lowered TTFT and gave +3% throughput (a bigger pool means fewer preemptions). The
  default is still 2048; a long single prompt may prefill faster with the larger budget (not
  measured yet). This needs a measurement over prompt lengths before changing the default.
- **KV capacity on 8 GB.** C=64 with ~424-token contexts needs ~27k positions and the pool has
  21k, so 383 preemptions per C=64 benchmark. FP8 KV (phase 6) halves the bytes per position.
- **The KV pool sizing is conservative:** the worst step peaks at 85.7% of the device for a 90%
  target, so about 300 MiB (~170 blocks) are unused.
- **Batch-invariant attention has no split-KV**, so one long request uses only 8 of 36 SMs
  (+26% at 8192 context). A split at fixed absolute positions, merged in a fixed order, would
  stay invariant.
- **Prefill is compute-bound and still on cuBLAS + FlashInfer** (2048 tokens in ~174 ms); at C=64
  47% of the time is prefill. Not a phase 3 target.
- **The phase 2 contiguous path** (`KVCache`, `generate`, its CUDA graph) is still in the code:
  the phase 2 tests and the profile tooling use it.
- **The model itself:** in the demo Qwen3-1.7B answers "İstanbul" as Türkiye's capital (without
  thinking mode). This is the model's knowledge, not an engine error: HF transformers (bf16,
  greedy, same chat template) starts with the same words, "Türkiye'nin başkenti **İstanbul**dır.
  İstanbul, Türkiye'nin en büyük şeh" (checked 2026-12-18).
