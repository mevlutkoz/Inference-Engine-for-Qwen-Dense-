# Phase 7 plan: speculative decoding

The user said "başla tamamla" (2026-12-30): write the plan and carry the phase through without stopping for approval. Decisions are logged in section 8.

## 1. What will we do?

A cheap proposer guesses the next k tokens. The target model (Qwen3-1.7B) checks all of them in **one** forward pass that reads the weights once, and keeps the longest correct prefix plus one token of its own.

We build three proposers:
- n-gram prompt lookup;
- a draft model (Qwen3-0.6B);
- EAGLE-3 (a ready head: `AngelSlim/Qwen3-1.7B_eagle3`).

All three share one verifier and one rejection sampler, inside the engine.

## 2. Why is it needed?

At batch size 1 every token reads all 3.44 GB of weights. Phase 2 reached 93.8% of that bandwidth ceiling, so plain decoding cannot get faster. A verification pass of k+1 tokens costs about the same as one decode step, because it is still memory-bound. Each accepted guess is therefore an almost free token.

With per-token acceptance probability α and k guesses:
- expected tokens per verification = (1 - α^(k+1)) / (1 - α);
- speedup ≈ that number × t_target / (t_target + k × t_draft + overhead).

## 3. Options and SOTA

| Method | What it is | Who uses it | Pros | Cons |
|---|---|---|---|---|
| Draft model | A small model of the same family proposes k tokens | vLLM, SGLang, llama.cpp | General | The draft costs time: Qwen3-0.6B is about 1/3 of the 1.7B read; its KV doubles memory |
| N-gram / prompt lookup | Copy the tokens that followed the last n tokens earlier in the context | vLLM, HF assisted generation | Free, no model | Helps only on repetitive text (code, summaries, edits) |
| Medusa | Extra heads on the target predict t+2.. | TGI | No separate model | Weaker than EAGLE; needs trained heads |
| **EAGLE-3** | A 1-layer draft head fed with the target's low, mid and high hidden states | vLLM, SGLang, TensorRT-LLM (SOTA 2025-26) | Highest acceptance at about 1/30 of the target's cost | Needs a trained head and the target's hidden states |
| Tree verification | Several candidate branches verified at once | EAGLE-2/3, SGLang | More accepted per pass | Tree attention masks; more rows per pass |

**SOTA:** EAGLE-3 (often with tree drafts) for chat, and n-gram for repetitive text. We do EAGLE-3 with a chain draft (no tree) plus the other two methods.

## 4. Our choice and why

1. **Verification on the batch-decode CUDA graph.** Request r with last token t0 and guesses d1..dk becomes k+1 one-token rows on the same block table, at positions s, s+1, .., s+k.
   - In every layer, the K/V of all rows are written before attention reads them, so row j sees rows < j.
   - The result is exactly a causal verification pass, captured as a graph, without new kernels.
   - Several requests can verify in one step, up to 64 rows.
2. **Rejection sampling (Leviathan et al. 2023).** Accept d with probability min(1, p(d)/q(d)); on a rejection, sample from norm(max(0, p - q)). The output distribution is exactly the target's.
   - Greedy is the special case "accept iff argmax == d".
   - For n-gram, q is one-hot.
3. **Engine integration:** `LLMEngine(..., speculative=SpecConfig(...))`.
   - Decode-only steps speculate; steps with a prefill run normally.
   - Rejected positions are simply not counted: their K/V slots are overwritten next round. Blocks stay allocated to the request.
4. **Sampling options in speculative mode:** greedy, temperature, top-k, top-p, seed. Penalties, logprobs, grammars and min_tokens are refused with an error, as vLLM did for years.

## 5. Sub-steps

1. Rejection sampler (`qengine/spec_decode/rejection.py`) and tests: the exact distribution equals the target's, plus a chi-square sampling test.
2. Verification rows on the decode graph. Test: logits equal sequential decoding (bit-exact in batch-invariant mode).
3. Engine integration with the n-gram proposer. Tests: greedy output identical to non-speculative (batch-invariant mode); EOS, max_new_tokens and stop strings inside an accepted run; blocks returned.
4. Draft-model proposer (Qwen3-0.6B, its own paged cache, graph decode).
5. EAGLE-3 proposer: target hidden-state taps, the AngelSlim head, its 1-layer KV cache.
6. Benchmarks: acceptance length and bs-1 speedup on chat, code and summarization for each method (`benchmarks/spec_bench.py`).
7. Phase end: docs, demo, BENCHMARKS, report.

## 6. Success criteria

| # | Criterion |
|---|---|
| 1 | Greedy speculative output is token-identical to non-speculative output (batch-invariant mode, all methods) |
| 2 | Sampling: the rejection sampler's output distribution equals the target distribution (exact computation + chi-square test) |
| 3 | At least one method gives a measured bs-1 speedup over the 100.5 tok/s baseline |
| 4 | A table of acceptance and speedup per method and task type |
| 5 | Full test suite green; normal (non-speculative) paths unchanged |

## 7. Open questions

- Best k per method (measured).
- Does EAGLE-3 need its draft-vocab mapping (d2t) in the checkpoint? Inspect the file.

## 8. Change log

- 2026-12-30: plan written; the user asked to proceed without an approval stop.
- 2026-12-30, sub-steps 2-5:
  - All proposals are greedy (one-hot q), as in vLLM's ngram and EAGLE paths. The rejection sampler stays exact for any deterministic proposer, and the draft needs no probabilities.
  - Draft K/V uses the target's block ids. A second cache tensor is indexed by the same block tables: no second allocator, and the draft follows preemption and prefix caching for free.
  - Catch-up: draft positions are processed lazily, as single-token rows of one graph replay. Long pile-ups (after a prefill) run eagerly, so EAGLE never holds more than ~32 hidden rows per request.
  - EAGLE-3 taps: inputs of layers 2, 14 and 25 (vLLM default).
    - Offline step-1 agreement on a chat answer: 41.2%. The (1, 13, 24) taps give 37.1%; (3, 15, 26) give 30.0%.
    - The model card reports an accept length of about 2.2 at k=2, so the head is moderate; this is not a wiring error.
  - Sampling features that need per-token state (penalties, min_tokens, logprobs, structured output) are refused in speculative mode.
  - Bug found by the tests: a model reused by a second engine kept EAGLE's taps on. Every engine now resets them.
