# Phase 7: Speculative decoding

## Summary (3 sentences)

A cheap proposer guesses the next k tokens, and Qwen3-1.7B checks all of them in one forward pass. That pass costs about one decode step, because decode is limited by reading the weights, not by math. We built three proposers on one shared verifier:
- n-gram lookup;
- a Qwen3-0.6B draft model;
- an EAGLE-3 head.

The verifier reuses our batch-decode CUDA graph, and a rejection sampler keeps the output distribution exactly the target's. Batch-size-1 decode went from 99 tok/s to 131 tok/s on chat (EAGLE-3, 1.31×) and to 176 tok/s on code edits (1.77×). Greedy output is token-identical to the non-speculative engine in batch-invariant mode.

## Problem: what was missing before this phase?

After phase 2, one decode step reads all 3.44 GB of weights to produce **one** token. Phase 2 already reached 93.8% of the bandwidth ceiling: about 100 tok/s, and plain decoding cannot go faster.

Yet the GPU is mostly idle during that step. A step over 5 tokens reads the same 3.44 GB and takes almost the same 10 ms. The question is how to get 5 useful tokens into one step when each token depends on the previous one.

## Idea: guess first, then check all guesses at once

Analogy: a typist (the big model) and a fast assistant who guesses how the sentence goes on. The typist does not type the guesses. They read them all at once, keep the correct beginning, and fix the first wrong word. Correct guesses are free.

```
last real token t0 = "def", proposer guesses: d1="merge" d2="(" d3="a" d4=":"

verify pass (ONE target forward, 5 rows, one decode-graph replay):
  row   token   position   target's choice after it
  0     def     s          merge   == d1 ✓
  1     merge   s+1        (       == d2 ✓
  2     (       s+2        a       == d3 ✓
  3     a       s+3        :       == d4 ✓
  4     :       s+4        list    (bonus token)
=> 5 tokens from one pass; on a mismatch at row j: d1..dj + the target's own token
```

Every row is a single-token decode row on the **same** block table, at its own position. In every layer, all rows' K/V are written to the cache before attention reads it, so row j sees rows < j. That is exactly a causal pass over k+1 tokens. It runs on the existing decode graphs, with no new kernel.

The expected number of tokens per pass, with per-token acceptance α and k guesses, is (1 - α^(k+1)) / (1 - α). The speed is that number × t_target / (t_target + k·t_draft + overhead). So a proposer must be **accurate and cheap**.

**Sampling.** Accept guess d with probability min(1, p(d)/q(d)). On a rejection, draw from normalize(max(0, p - q)). The emitted token then has exactly the target distribution p. Our proposers are greedy (q is one-hot), so the rule becomes: accept with probability p(d), otherwise draw from p without d.

## Alternatives and SOTA

| Method | What it is | Who uses it | Pros | Cons |
|---|---|---|---|---|
| Draft model | A small model of the same family proposes | vLLM, SGLang, llama.cpp | General; high acceptance | The draft costs time (0.6B ≈ 1/3 of a 1.7B step); its KV halves the cache |
| **N-gram / prompt lookup** | Copy what followed the last n tokens earlier in the context | vLLM, HF | Free, no model, no memory | Only helps when the answer copies the prompt |
| Medusa | Extra heads on the target predict t+2, t+3... | TGI | No separate model | Weaker than EAGLE |
| **EAGLE-3** (SOTA) | A one-layer head reading the target's hidden states | vLLM, SGLang, TensorRT-LLM | Accuracy close to a draft model at ~1/15 of its cost | Needs a trained head per target |
| Tree verification | Several candidate branches verified in one pass | EAGLE-2/3, SGLang | More accepted per pass | Tree attention masks, more rows |

## Decisions we made and why

1. **Verification on the decode graph.** We use single-token rows of one replay instead of a new "multi-token decode" kernel.
   - The FlashInfer decode wrapper and our batch-invariant kernel already handle any number of rows per block table.
   - The k+1 rows cost one replay of the 8-row graph.
   - In batch-invariant mode the rows are bit-identical to sequential decoding (tested).
2. **Greedy proposals for all methods** (as vLLM's ngram and EAGLE paths do). The rejection sampler stays exact, and the draft needs no probability output.
3. **The draft's K/V uses the target's block ids.** A second cache tensor is indexed by the same block tables. So there is no second allocator and no second prefix cache, and preemption needs no extra code.
   - EAGLE's cache is 1 layer, +3.6% per block.
   - The 0.6B draft's cache is 28 layers, so the pool is split in half.
4. **Lazy catch-up.** Before proposing, the draft processes the positions it has not seen (1 to k+1 after a verification), as rows of one graph replay. After a prefill, long pile-ups run eagerly, so EAGLE holds at most ~32 hidden-state rows per request.
5. **EAGLE-3 taps** at the inputs of layers 2, 14 and 25 (the vLLM default). We measured the head offline: step-1 agreement was 41% with these taps, 37% with (1, 13, 24) and 30% with (3, 15, 26).
6. **Refused in speculative mode:** penalties, min_tokens, logprobs, structured output. They need per-token state the verifier would have to replay; vLLM refused them for a long time too.
7. **No tree drafts.** A chain is simpler, and the measurements below show that the proposer's cost (not the tree) is our limit.

## Code tour

- **`qengine/spec_decode/rejection.py`**
  - `target_probs()` builds the target distribution in the phase 4 order: temperature → min-p → top-k → top-p, with ties kept.
  - `rejection_sample()` takes [R, K+1, V] target probabilities and [R, K] drafts and returns the accepted count and the next token per request, in one batched GPU call.
- **`qengine/spec_decode/proposers.py`**
  - `NgramProposer` searches the context with NumPy sliding windows, from n = 4 down to 2, and uses the most recent match.
  - `_ModelProposer` holds the shared machinery: catch-up rows, eager catch-up for long pile-ups, and k−1 greedy decode steps.
  - `DraftProposer`: row p reads `token_ids[p]`.
  - `Eagle3Proposer`: row p reads `token_ids[p+1]` and the target's hidden rows at p (through `fc`); later steps read the head's own pre-norm output.
- **`qengine/spec_decode/eagle3.py`** has `Eagle3Draft`, the one-layer head. It has the runner's model interface; its hidden input and output go through fixed buffers, so it is CUDA-graph capturable. `load_eagle3()` reads the AngelSlim checkpoint with `weights_only=True`.
- **`qengine/spec_decode/decoder.py`**
  - `SpecConfig`.
  - `SpeculativeDecoder.step()`: choose k per request (never past max_new_tokens or max_model_len, never preempting anyone), propose, build the verify rows, accept, then append tokens one by one.
  - Appending stops at the first EOS, stop token, stop string or length limit. Then it sets `num_computed` and registers full blocks for prefix caching.
- **`qengine/model/qwen3.py`**: `enable_aux()` / `disable_aux()`, the EAGLE taps. They copy the residual stream at chosen layer inputs into a fixed buffer.
- **`qengine/engine/llm_engine.py`**
  - The `speculative=` argument.
  - The KV pool split for draft K/V; the draft's graph memory is measured as well.
  - Decode-only steps go to the speculative step; normal steps notify the proposer.
- **`qengine/engine/scheduler.py`**: `append_token()` and `register_full_blocks()` were split out of `update()`, so normal and speculative steps share the same finish rules.
- **`qengine/engine/core.py`**: one output per request with all its new tokens (the API process already streamed lists).

## How the pieces interact

```
LLMEngine.step()
   scheduler.schedule()
   ├─ any prefill chunk? ──> normal step (phase 3)  ──> proposer.after_normal_step()
   │                                                     (EAGLE: keep target hidden rows;
   │                                                      long pile-ups: eager catch-up)
   └─ decode only ──> SpeculativeDecoder.step()
        _choose_k      k_r = min(k, tokens left, room in max_model_len, free blocks)
        proposer.propose
           catch-up rows (1 graph replay)  ──> d1
           k-1 decode replays of the draft ──> d2..dk
        runner.forward(rows t0,d1..dk per request)   one target graph replay
        _accept        greedy: longest argmax prefix; sampling: rejection_sample()
        append tokens one by one (EOS / stop / length stop early), num_computed, prefix blocks
        proposer.after_verify (EAGLE: hidden rows of the accepted positions)
```

## Measurements

The settings were:
- RTX 5070 Laptop on AC power.
- Qwen3-1.7B bf16, batch size 1, greedy, non-thinking chat template, 256 new tokens.
- 3 prompts per task; 1 warmup + 5 runs per prompt, median; tasks averaged over their prompts.

Decode tok/s excludes the prefill. The cell format is tok/s (speedup, tokens per target forward).

| Method | k | chat | code edit | summarize | KV room (tokens) |
|---|---|---|---|---|---|
| none | – | 99.7 (1.00×, 1.00) | 99.2 (1.00×, 1.00) | 98.6 (1.00×, 1.00) | 21,984 |
| n-gram | 2 | 102.1 (1.02×, 1.04) | 130.3 (1.31×, 1.34) | 104.9 (1.06×, 1.08) | 21,008 |
| n-gram | 4 | 102.3 (1.03×, 1.04) | 139.2 (1.40×, 1.43) | 106.4 (1.08×, 1.10) | 21,008 |
| n-gram | 6 | 102.3 (1.03×, 1.04) | 143.4 (1.45×, 1.47) | 106.4 (1.08×, 1.10) | 21,008 |
| EAGLE-3 | 2 | **131.1 (1.31×, 1.59)** | 167.6 (1.69×, 2.05) | **137.0 (1.39×, 1.68)** | 15,968 |
| EAGLE-3 | 3 | 128.1 (1.28×, 1.67) | **175.6 (1.77×, 2.30)** | 132.8 (1.35×, 1.75) | 15,968 |
| EAGLE-3 | 4 | 119.9 (1.20×, 1.68) | 171.2 (1.73×, 2.41) | 124.8 (1.27×, 1.78) | 15,968 |
| EAGLE-3 | 6 | 107.2 (1.08×, 1.70) | 156.6 (1.58×, 2.49) | 111.3 (1.13×, 1.79) | 15,968 |
| draft 0.6B | 2 | 120.6 (1.21×, 2.20) | 139.3 (1.40×, 2.54) | 131.8 (1.34×, 2.43) | 4,320 |
| draft 0.6B | 3 | 112.3 (1.13×, 2.48) | 142.2 (1.43×, 3.14) | 128.2 (1.30×, 2.88) | 4,320 |
| draft 0.6B | 4 | 103.6 (1.04×, 2.70) | 138.9 (1.40×, 3.61) | 122.9 (1.25×, 3.27) | 4,320 |
| draft 0.6B | 6 | 88.1 (0.88×, 2.98) | 129.4 (1.30×, 4.33) | 114.9 (1.16×, 3.97) | 4,320 |

Peak memory: 5.92 GiB (n-gram), 6.13 GiB (EAGLE-3 and draft); baseline 5.93 GiB. These are with `gpu_memory_utilization` 0.9: the KV pool fills what is left.

Plain decoding is bounded by the bandwidth ceiling of 107.6 tok/s (phase 0). EAGLE-3 passes it: 1.22× on chat and 1.63× on code edits.

**Which method wins where:**

| Situation | Best | Why |
|---|---|---|
| Open chat | EAGLE-3 k=2 (1.31×) | n-gram finds nothing to copy (1.04 tokens/pass) |
| Code edits | EAGLE-3 k=3 (1.77×); n-gram k=6 1.45× with no memory cost | Much of the answer repeats the prompt |
| Summaries | EAGLE-3 k=2 (1.39×) | Names and phrases are copied, but most text is new |
| Memory-tight serving | n-gram | No weights; the KV pool keeps 96% of its room |
| Highest acceptance | draft 0.6B (up to 4.33 tokens/pass) | Its cost (~3.9 ms per draft step, ~40% of a target step) eats the gain |

**Cost model check**, computed from the table as time per pass = acceptance length / tok/s:
- Plain decode: 10.0 ms (99.7 tok/s = 92.7% of the 107.6 tok/s bandwidth ceiling).
- EAGLE-3: 12.1 ms per pass at k=2 and 15.9 ms at k=6. So one extra draft step costs ≈ 0.95 ms.
  - That is mostly CPU work: a FlashInfer plan, the input copy and the graph launch for a one-layer model.
  - The head's GPU time is ~0.15 ms.
- Draft model: 18.2 ms at k=2 and 33.8 ms at k=6, so ≈ 3.9 ms per draft step. The 0.6B weights take 1.2 GB, about 3.2 ms at the measured 370 GB/s, plus overhead.
- So the more accurate the proposer, the larger k should be, but only while one draft step costs much less than the expected gain.

Demo (`scripts/demo_phase7.py`, code prompt, 300 tokens):

| Method | tok/s | tokens per pass |
|---|---|---|
| none | 98.8 | 1.00 |
| ngram k=4 | 154.2 | 1.59 |
| eagle3 k=3 | 197.6 | 2.60 |
| draft k=2 | 140.7 | 2.60 |

The text was identical for all four.

**Correctness:**
- Greedy output is token-identical to the non-speculative engine for every method. This covers:
  - EOS inside an accepted run, max_new_tokens, a stop string;
  - chunked prefills next to verify steps;
  - preemption.
- Verification rows are bit-identical to sequential decode steps (batch-invariant mode).
- Rejection sampler, chi-square over 400k trials (critical value 29.9 at significance 1e-4):

  | Proposer | First token | Second token |
  |---|---|---|
  | Draft distribution | 4.2 | 14.6 |
  | One-hot | 3.5 | 14.4 |

- Full suite: **660 passed** (642 before).

## Try it yourself

```
uv run python scripts/demo_phase7.py            # code edit: all four methods, same text, tok/s
uv run python scripts/demo_phase7.py --chat     # an open question
uv run python benchmarks/spec_bench.py --method eagle3 --k 3
uv run pytest tests/test_spec_decode.py tests/test_spec_rejection.py -s
```

In code: `LLMEngine(model, ..., speculative=SpecConfig("eagle3", 3, draft_dir="models/Qwen3-1.7B_eagle3"))`.

## Open questions / known limitations

- **EAGLE's per-step CPU cost** (~0.95 ms) is ~6× its GPU time. Capturing all k draft steps plus the verification in one CUDA graph (as SGLang does) would cut most of it.
- **The AngelSlim head is moderate:** step-1 agreement is 41% on our chat answer, and the card reports an accept length of ~2.2 at k=2. A better-trained head, or tree drafts, would raise acceptance.
- **KV room:** EAGLE costs 6,000 tokens of room. Most of that is the draft runner's two 128 MiB FlashInfer workspaces and its graph pool, not the head itself (262 MB). The 0.6B draft leaves only 4,320 tokens.
- **Supported sampling:** temperature, top-k, top-p, min-p and seeds are supported; penalties, min_tokens, logprobs and structured output are refused.
- **Concurrency:** at high concurrency the GPU is no longer idle during decode (phase 3: 1,782 tok/s at C=64), so speculation helps less. Our verify steps are capped at 64 rows. Speculation is a latency optimization for small batches.
- **4B models:** there is no EAGLE-3 head here for Qwen3-4B-Instruct-2507; n-gram and a 0.6B/1.7B draft would work unchanged.
