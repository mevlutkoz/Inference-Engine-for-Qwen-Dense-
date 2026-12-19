# Phase 4 plan: sampling and structured output

Status: **approved by the user on 2026-12-18**, including the new dependency `xgrammar==0.2.9`.

## 1. What will we do in this phase?

Replace the engine's single `argmax` with a real sampler. Every request in a batch can have its
own temperature, top-k, top-p, min-p, penalties, seed, stop strings and logprobs request. On
top of the sampler we add structured output: a request can demand JSON that follows a schema
or text that matches a regex, and every token the model is not allowed to produce is masked
out before sampling. Generated tokens are turned back into text incrementally, so streaming
(phase 5) never prints a half-written Turkish character.

## 2. Why is it needed?

After phase 3 the engine is fast and serves 64 requests at once, but it can only do one thing:
pick the most likely token (`logits.argmax(dim=-1)` in `LLMEngine.step`). What is missing:

- **Diversity:** chat models are tuned to be sampled (Qwen3 recommends temperature 0.6, top-p
  0.95, top-k 20 in thinking mode). Greedy decoding on Qwen3 tends to loop.
- **Control:** applications need stop strings (`"\n\n"`, `"</answer>"`), penalties against
  repetition, logprobs (for scoring, classifiers, confidence), and reproducible runs (seeds).
- **Machine-readable output:** tool calling and agents need output that *always* parses. Asking
  the model nicely in the prompt works most of the time; masking works every time.
- **Text, not ids:** a Turkish `ğ` is 2 bytes in UTF-8, and an emoji is 4. The tokenizer can
  split them across tokens: measured on our tokenizer, `" 🚀"` comes out as 3 tokens and the
  first two decode to nothing valid. A streaming server must hold those bytes back.

Cost model: one decode step at bs=1 takes ~10 ms. The logits row has 151,936 entries
(608 KB in fp32). A sampler that reads it a few times costs ~10-50 µs on the GPU, i.e. well
under 1% of a step, if it does not sort the vocabulary and does not add CPU syncs. A full sort
of 64 x 151,936 values is a different story, which is why sort-free kernels matter (sub-step 1).

## 3. Options and SOTA

| Topic | Option | Who uses it | Pros | Cons |
|---|---|---|---|---|
| top-k / top-p | sort the vocabulary, cumulative sum, cut | HF `generate`, older vLLM fallback | simple, exact | a full sort per row: slow at large batch and vocab |
| | **sort-free rejection sampling** (FlashInfer: draw, check the drawn token against a pivot, retry within a shrinking range) | **vLLM V1 (FlashInfer sampler), SGLang (SOTA)** | no sort, one fused kernel, per-row parameters | needs a kernel library; random stream tied to the row index |
| Seeded sampling | one global generator per batch | simple engines | one launch | the result depends on which other requests are in the batch |
| | per-request `torch.Generator`, one noise launch per seeded row | **vLLM V1** | seed belongs to the request | one extra launch per seeded request |
| | **counter-based noise keyed by (seed, output index)**, Gumbel-max / exponential race | **SGLang deterministic mode (`multinomial_with_seed`)** | one kernel, independent of batch position, survives preemption | our own kernel |
| Penalties | per-step `[rows, vocab]` token counts from padded token ids (`scatter_add`) | **vLLM V1** | stateless, survives preemption | rebuilds counts every step |
| | persistent per-request count tensors, updated incrementally | SGLang (penalizer orchestrator) | O(1) per step | state to keep in sync with preemption |
| Logprobs | **raw**: log-softmax of the model's logits, before penalties/temperature | **vLLM V1 default** | the model's own belief; comparable across settings | not the distribution actually sampled from |
| | processed: after penalties, temperature, top-k/p | vLLM V0, `logprobs_mode` option in V1 | what the sampler used | depends on sampling settings |
| Stop strings | **check the newly decoded text (plus a short tail) for every stop string; hold back up to `len(stop) - 1` characters while streaming** | **vLLM V1 detokenizer** | catches strings split across tokens; nothing is shown then taken back | per-token string work on the CPU |
| Incremental detokenization | prefix/read offsets: re-decode a small window, emit only when no U+FFFD at the end | vLLM V0, TGI | pure Python, easy to explain | re-decodes a window per token |
| | **`tokenizers.decoders.DecodeStream`** (same idea, in Rust) | **vLLM V1 fast path** | fast, already in our venv (tokenizers 0.23.3) | a black box unless we explain the algorithm |
| Structured output | regex/JSON -> finite-state machine, token index precomputed (Outlines, `outlines-core`) | Outlines, TGI | simple masks at runtime | slow compilation, poor fit for recursive JSON |
| | **pushdown automaton (CFG) with context-independent tokens precomputed** (XGrammar, XGrammar-2 since 2026) | **vLLM (default choice in `auto` mode for JSON schema), SGLang, TensorRT-LLM, MLC (SOTA)** | full JSON schema + regex + EBNF, µs-level masks, compile cache | a new dependency |
| | Earley parser + lexer in Rust (llguidance 1.11) | vLLM `guidance` backend, Azure | no compile step, very broad JSON-schema coverage | second-best fit for our "learn one well" goal |
| Mask timing | compute the mask after the forward pass | naive | simple | the CPU mask time adds to every step |
| | **compute the bitmask on the CPU while the GPU runs the forward pass** | **vLLM V1, SGLang (overlap)** | hidden latency | the matcher must already know the previous token |

## 4. Our choices and why

- **Pipeline order = vLLM V1**, applied to fp32 logits of the rows that sample this step:

  ```
  logits --> raw logprobs (if asked) --> grammar bitmask (-inf) --> min_tokens (EOS -inf)
         --> penalties --> temperature --> min-p --> top-k --> top-p --> draw token
  ```
  - Greedy rows (`temperature == 0`) take `argmax` after the bitmask and penalties.
  - An all-greedy batch keeps today's single `argmax` (fast path).
  - HF applies min-p *after* top-k/top-p; the phase document explains the difference, and tests
    use our documented order.
- **Unseeded rows:** FlashInfer's fused, sort-free `top_k_top_p_sampling_from_logits` with
  per-row tensors for temperature, top-k and top-p, plus `min_p_sampling_from_probs` when min-p is
  set. Verified today on sm_120 (it JIT-compiled and ran). FlashInfer's `batch_invariant=True`
  sampling raises on sm_120 ("limit is SM100/SM103/SM107"), like its GEMM and attention.
- **Seeded rows: our own Triton kernel**, the exponential race `argmax(p_i / E_i)`, `E_i ~ Exp(1)`,
  with noise from Philox keyed by `(seed, output index)`.
  - Measured today: FlashInfer's per-row seed tensor still gives a different token when the
    same (seed, offset, logits) sits in a different row. A seed in FlashInfer is therefore not
    a property of the request.
  - With our key, a seeded request gets the same random numbers whatever batch it is in and
    after a preemption, because the output index does not change when the request is
    recomputed.
  - In `batch_invariant` mode the logits are already bit-identical, so seeded sampled outputs
    become bit-identical alone vs in any batch.
  - top-k / top-p / min-p filtering for these rows uses FlashInfer's deterministic row-wise
    masking kernels, or ours if those depend on the row.
  - Sub-step 2 measures this kernel against the FlashInfer path. If it is as fast, it may
    serve every row; that decision is made on numbers and logged.
- **Penalties:** vLLM V1 semantics. Repetition penalty (CTRL/HF formula: divide positive
  logits, multiply negative ones) over prompt + output tokens. Presence and frequency
  (OpenAI formula) over output tokens only. Counts are rebuilt each step with `scatter_add`
  from padded token ids: stateless, so preemption cannot desync them. If profiling shows it
  matters at B=64, switch to incremental counts.
- **`min_tokens`:** small and needed by the API phase. Stop tokens get -inf until the request
  has that many output tokens.
- **Logprobs:** raw (vLLM V1 default). Per sampled token we return its logprob and the top-N
  alternatives (N <= 20, like OpenAI), computed on the GPU and copied in the same sync as the
  tokens. Prompt logprobs are out of scope (phase 5 if the API needs `echo`).
- **Detokenization: `DecodeStream`** as the engine path, one per request. Our own short
  prefix/read-offset reference implementation in the tests explains the algorithm and
  cross-checks it.
- **Stop strings:** vLLM V1 algorithm.
  - After each token, search the new text plus the last `max_stop_len - 1` characters.
  - On a match, truncate (the stop string is excluded unless `include_stop_str_in_output`) and
    finish the request with `finish_reason="stop"`.
  - Streaming output holds back `max_stop_len - 1` characters.
  - Stop token ids (`stop_token_ids`) are checked on ids, before detokenization.
- **Structured output: XGrammar 0.2.9** (needs your approval as a new dependency, see section 7).
  - JSON schema, regex and EBNF.
  - A `GrammarCompiler` with a cache, so a schema is compiled once.
  - One `GrammarMatcher` per request; the bitmask is an int32 `[rows, ceil(V/32)]` in pinned
    memory.
  - **Overlap:** launch the forward pass, fill the bitmasks on the CPU while the GPU works, then
    copy them and apply them to the logits.
  - Model vocab (151,936) > tokenizer vocab (151,669): the padding ids are always masked.
  - Tests use `enable_thinking=False`. A grammar that allows a free `<think>` block first is a
    phase 5 topic (reasoning parser, structural tags).
- **CUDA graphs:** the decode graph still ends at the logits. The sampler runs after it, eager
  (as in vLLM V1), with preallocated parameter buffers so it allocates nothing per step.

## 5. Sub-steps

1. **SamplingParams and the batched sampler (unseeded).**
   - Validated params: temperature, top-k, top-p, min-p, `max_new_tokens`.
   - Per-step parameter tensors built only for the rows that sample.
   - Greedy fast path; FlashInfer sort-free path for the rest.
   - Tests: an exact distribution check (chi-square against the analytically filtered
     distribution) for each parameter and for a batch with mixed parameters; temperature 0 ==
     greedy; every phase 3 greedy test unchanged.
   - Measure: sampler µs at B = 1/16/64 vs a sort-based torch reference.
2. **Seeded sampling.**
   - Triton exponential-race kernel keyed by (seed, output index).
   - Tests: the same seed gives the same tokens across runs, batch positions, batch
     compositions and after preemption (bit-identical in `batch_invariant` mode; in default
     mode the same batch gives the same result).
   - Chi-square distribution test of the kernel. Measured against FlashInfer.
3. **Penalties and min_tokens.**
   - Repetition/presence/frequency with vLLM semantics; min_tokens.
   - Tests: exact equality with a plain-torch reference, and with HF
     `RepetitionPenaltyLogitsProcessor`; correct after preemption (counts come from token_ids).
4. **Logprobs.**
   - Sampled-token logprob + top-N, raw mode.
   - Tests: equality with fp32 `log_softmax` of the same logits; greedy token has rank 1;
     mixed batch (some rows ask, some do not).
5. **Incremental detokenization and stop strings.**
   - `DecodeStream` per request; text and finish reasons on the request; hold-back for
     streaming; `stop`, `stop_token_ids`, `include_stop_str_in_output`.
   - Tests:
     - Turkish (ş ğ ı İ ç ö ü) and emoji text: the streamed chunks joined == the full decode,
       and no chunk contains U+FFFD.
     - Each stop string is split at every possible token boundary.
     - The stop string is excluded or included as asked.
     - The reference offset algorithm == `DecodeStream`.
6. **Structured output with XGrammar** (after the dependency is approved).
   - Grammar compiler with a cache; matcher per request.
   - Bitmask fill overlapped with the forward pass; apply kernel on sm_120 verified first.
   - Tests:
     - JSON schema validity with pydantic, which is already in the venv.
     - Regex with `re.fullmatch`.
     - A masked token is never sampled.
     - Correct after preemption: the matcher only sees accepted tokens.
   - Measure: ITL with and without the grammar, overlap on vs off.
7. **Benchmark, profile, docs.**
   - Sampling cost table (greedy vs each mode, B = 1/16/64), structured-output overhead, serving
     run with Qwen3's recommended sampling settings.
   - nsys view of the sampler kernels.
   - `docs/phase-4.md`, demo `scripts/demo_phase4.py`, BENCHMARKS, glossary, questions.

## 6. Success criteria and tolerances (fixed now)

- **Every sampling parameter has a test** (roadmap criterion).
  - Distribution tests use fixed seeds, so they are deterministic, not flaky. They pass if the
    chi-square p-value is > 1e-3 with >= 100k draws.
  - Penalties: exact (bit-identical fp32) against the torch reference.
  - Logprobs: within 1e-5 absolute of fp32 `log_softmax` of the same logits.
- **Seeds.** The same seed gives identical tokens across runs. In `batch_invariant` mode they
  are identical alone vs in any batch and after preemption.
- **Streaming text.** Joined chunks == full decode for every test text, and no chunk ever ends
  in a partial UTF-8 character.
- **Stop strings.** They are found at every token split position, and the output never contains
  text after the stop string.
- **Structured output.** **100% valid** over >= 200 generations (>= 5 JSON schemas + >= 2 regexes,
  temperature 1.0). The roadmap says "always valid": a single invalid output fails the test.
- **Latency (measured on AC, median of >= 5 runs).**
  - All-greedy bs=1 decode stays within 2% of phase 3 (>= 97.7 tok/s vs 99.7).
  - Sampling with top-k/top-p at bs=1 within 3% of greedy, and at B=64 within 5%.
  - JSON-schema decoding at bs=1: ITL within 10% of unconstrained, with the overlap.
- Full test suite green; peak VRAM reported.

## 7. Risks and open questions

- **New dependency (approval needed): `xgrammar==0.2.9`.**
  - What it does: compiles JSON schemas, regexes and EBNF grammars and produces per-step token
    bitmasks.
  - Alternatives: llguidance (Rust Earley parser, vLLM's other backend), or our own FSM
    (weeks of work, and no recursive JSON).
  - `uv pip install --dry-run` in our venv: it adds **only xgrammar itself**. Its requirements
    (torch, triton, transformers, pydantic, numpy, apache-tvm-ffi) are already installed at
    compatible versions, and nothing gets upgraded.
  - Its GPU apply kernel must be checked on sm_120 before we rely on it. If it fails, the
    fallback is one `masked_fill` with an unpacked mask, or our own small Triton kernel.
- FlashInfer sampling kernels JIT-compiled on first use (~7 min for `topk` + `sampling`). They
  are now cached in the venv; a fresh venv pays it once.
- The Philox noise in our seeded kernel uses `tl.rand`; its stream for a given (seed, offset)
  must be stable across Triton versions for seeds to stay reproducible across upgrades. We
  pin triton 3.9 and document it.
- Qwen3 thinking mode plus a grammar: out of scope here (phase 5), stated in the limitations.

## 8. Change log

- 2026-12-18: plan approved ("SOTA yaklaşım buysa devam et"); xgrammar 0.2.9 approved.
- 2026-12-18, sub-step 1 (decisions taken under the delegated "most correct / SOTA" rule):
  - **Noise-based draws are not used for unfiltered rows.**
    - Measured: torch's fp32 `exponential_()` never goes below 2^-24 = 5.96e-8 over 1e8
      draws.
    - So argmax(p / Exp(1)) (vLLM's `random_sample`), Gumbel-max and FlashInfer's
      `sampling_from_logits` under-sample tokens with p < ~6e-8 x p_max. On the
      temperature-0.7 test row: 36-42 tail draws vs 148.4 expected; chi-square p = 1.7e-5.
    - Rows without top-k/top-p now take softmax + FlashInfer inverse-CDF sampling over the
      probabilities: 170 tail draws, p = 0.011.
    - Sub-step 2's seeded race kernel must therefore build its Exp(1) noise from more than 24
      random bits.
  - **Top-k path added.**
    - When every sampling row has 1 <= top_k <= 1024, one `torch.topk` picks the candidates.
      Temperature, min-p, top-p and the draw then run on [R, k_max].
    - This is exact: min-p is a ratio to the max, and top-p is applied after top-k.
    - Kernel time per step at R = 64: 244 µs vs 1157 µs on the full-vocab path; the sort-based
      torch reference takes 7.3 ms wall-clock.
    - Qwen3's recommended settings (k = 20) always take this path.
  - **Open:** the full-vocab path costs 1.16 ms of kernel time at R = 64 (9% of a decode
    step).
    - FlashInfer's fused kernel runs a radix top-k mask even for k = V, and the fp32
      copy + divide add more.
    - To be revisited with sub-step 2's single-pass Triton kernel and measured end to end in
      sub-step 7.
- 2026-12-18, sub-step 1, toolchain incident:
  - **What happened.**
    - `qengine/sampling/sampler.py` imported flashinfer before `qengine.cuda_env` had set
      CUDA_HOME, so FlashInfer cached `/usr/local/cuda` (13.3).
    - Its `topk` and `sampling` modules were built with 13.3.
    - In the full test run, the four attention modules were silently rebuilt with 13.3 as well.
  - **Fix.**
    - `qengine/__init__.py` now imports `cuda_env`, plus a regression test that runs in a fresh
      interpreter; a mutant check showed it fails without the import.
    - The six wrongly built cache entries were deleted and rebuilt with the venv toolkit.
  - **The rebuild exposed a missing piece.**
    - FlashInfer's sampling kernels need cuRAND headers, which the pip CUDA 13.2 toolkit
      lacked.
    - The user approved option A: `nvidia-curand==10.4.2.66` (the CUDA 13.2 cuRAND line). It
      was the only package added.
  - **After the fix.** 329 tests pass. Speed is unchanged: bs=1 99.7 tok/s and bs=64
    4974 tok/s, vs 99.7 and 4976 in phase 3.
- 2026-12-18, sub-step 2 (seeded sampling):
  - **Kernel.** `qengine/kernels/seeded_sampling.py` is an exponential race on raw logits:
    argmax((x - x_max)/T - log E).
    - The noise uses 64 bits from Philox, keyed by splitmix(seed, output index), with the
      token id as counter.
    - The filters are thresholds in logit space and **keep ties** (HF semantics): top-k is
      x >= k-th value; min-p is x >= x_max + T ln(min_p); top-p comes from a fixed-order
      scan over the sorted candidates.
  - **Tests.**
    - 9 chi-square cases.
    - Exact bf16 ties at the top-k boundary.
    - Token identical alone vs at rows 0/17/63 of 64-row batches with mixed neighbours.
    - Engine (batch-invariant mode): alone == together == under preemption (9 preemptions),
      bit-identical.
    - Mutants caught: 24-bit noise, key without step, key with row, inclusive cumsum, strict
      threshold, engine passing num_steps.
  - **Bug found by the tests.** `cand[:, 0]` is a strided view that the kernel read as
    contiguous; the kernel wrapper now makes its [S] inputs contiguous.
  - **Kernel time (profiler).**

    | case | R=1 | R=64 |
    |---|---|---|
    | T only | 127 µs | 323 µs |
    | k=20, p=0.95 | 178 µs | 567 µs |
    | top-p without top-k (full sort) | 254 µs | 3260 µs |

  - **Decision:** unseeded rows stay on the faster paths of sub-step 1; seeded rows use this
    kernel.
  - **Open.**
    - The race walks a whole row in one program (one SM at R=1). Splitting rows into
      fixed-size chunks keeps batch invariance and would cut the R=1 cost; to be decided
      with the end-to-end bs=1 numbers of sub-step 7.
    - Seeded top-p without top-k pays a full sort.
- 2026-12-18, sub-step 3 (penalties, min_tokens):
  - **Incremental counts instead of a per-step rebuild** (the fallback this plan named).
    - Rebuilding the counts means turning every row's token history from Python lists into
      tensors at every step: milliseconds at 64 x ~2000 tokens.
    - Each penalized request now gets a slot in a GPU pool: int32 counts [V] and a bool
      prompt mask [V]. The slot is built once and +1'd on the GPU after every sampled token.
    - Preemption drops K/V, never tokens, so the counts stay valid; slots are released when
      the request finishes.
  - **Repetition penalty matches HF bit for bit, not vLLM.**
    - Measured: HF's x / rep (rep a Python float) equals x * fp32(1/rep), with the reciprocal
      taken in double.
    - A true division (vLLM) differs by 1 ulp on 23% of values; fp32(1)/fp32(rep) differs for
      1.1.
    - The kernel gets inv_rep from the host. It is launched with enable_fp_fusion=False so
      `x - freq*c` is not fused into an FMA; a mutant with fusion on fails the bit-exact test.
  - **Tests.**
    - Bit-identical to HF's RepetitionPenaltyLogitsProcessor plus bincount formulas over 6
      steps, for 14 requests.
    - The slot pool grows from 8 to 32 slots and frees them; min_tokens.
    - Engine: alone == batched == preempted, and no slot leaks.
    - Mutants caught: FMA on, counts not updated, prompt ignored, stale slot, true division.
  - **Cost.** Kernel time at R=64 with every row penalized:
    - The penalty kernel takes 340-358 µs. It moves ~127 MB, ~96% of the roofline.
    - k20/p0.95 + penalties: 1229 µs vs 243 µs without penalties, mostly because torch.topk on
      fp32 costs 632 µs vs ~230 µs on bf16.
    - Open: fp32 top-k after penalties.
- 2026-12-19, sub-step 4 (logprobs):
  - **No [R, V] log_softmax matrix.**
    - logprob = x_t - logsumexp(x), rank = 1 + #{x_i > x_t} (log_softmax keeps the order).
    - Our Triton kernel `qengine/kernels/logprobs.py` reads each bf16 row once with an online
      logsumexp and counts the rank in the same pass; top-N is torch.topk on the raw logits.
    - The first version (fp32 log_softmax, then gather, compare, topk) took 1.37 ms of kernel
      time at R=64 even for N=0. That run was measured on battery, so it is only indicative.
  - **API.** `SamplingParams.logprobs: int | None` (0..20); bools are rejected. The results
    land on `Request.logprobs`: one TokenLogprob(token_id, logprob, rank, top) per output
    token. Preemption keeps them, because recompute adds no entries.
  - **Tests.**
    - fp64 reference within 1e-5 for mixed batches (rows that do not ask get nothing).
    - Ranks: argmax, mid-rank and the last token.
    - Extreme rows: max in the last partial block, peaked, flat, shifted by -80; bf16 and fp32.
    - Raw mode ignores the sampling settings.
    - Engine: equal to the step's kept raw logits; greedy rank 1; logprobs change no token;
      identical under preemption.
    - Mutants caught: rank >=, bf16 softmax, row mix-up, unsorted top, no rescale, padding 0.
  - **Cost** (AC power; kernel time is the median of 5 interleaved A/B rounds).

    | R, N | old: fp32 log_softmax | new kernel + topk |
    |---|---|---|
    | 1, 0 | 36 µs | 29 µs |
    | 1, 20 | 78 µs | 60 µs |
    | 64, 0 | 1067 µs | 37 µs |
    | 64, 20 | 1735 µs | 254 µs (mostly torch.topk) |

    - The 37 µs at R=64 reads 19.4 MB at an effective 523 GB/s, above the DRAM roofline
      (370 GB/s): the logits are hot in L2.
  - **End to end** (`serving_bench.py --logprobs N`, every request asks).

    | C | without logprobs | N = 20 |
    |---|---|---|
    | 1 | 97.2 tok/s, ITL p50 10.13 ms (phase 3: 97.4) | 96.0 tok/s (-1.2%), ITL p50 10.25 ms |
    | 64 | 1779.9 tok/s, ITL p50 17.68 ms (phase 3: 1782.1) | 1719.7 tok/s (-3.4%), ITL p50 18.19 ms |

    - Requests that do not ask pay nothing.
    - Open: building 64 x 20 Python tuples per step in `to_host` is part of the ~0.5 ms at
      C=64.
    - A scratch script driving `LLMEngine.generate` directly measured 79 tok/s at bs=1. The
      phase-3 benchmark re-run today gives 97.2 tok/s, so there is no regression. Cause, found
      in sub-step 6: the script called build_model without EngineConfig, so model.engine is
      None and the engine runs without CUDA graphs. Its A/B percentages compare like with
      like, but not its absolute numbers.
- 2026-12-19, sub-step 5 (incremental detokenization, stop strings):
  - **`qengine/tokenizer/detokenizer.py`: one IncrementalDetokenizer per request**, created only
    when the engine has a tokenizer (`LLMEngine(..., tokenizer=tok)`); the engine stays
    token-only otherwise.
  - **No prompt priming.** The ByteLevel decoder is context-free (bytes concatenate). Tested:
    decode(prompt + output) == decode(prompt) + streamed text.
  - **Stop strings.**
    - After each chunk, search only where a match could end inside it: from
      len(text) - len(chunk) - len(stop) + 1.
    - The earliest match wins (vLLM returns the first stop in list order that matches; the
      earliest position is the more correct choice for several stops). Ties go to the first
      listed.
    - Stop strings are ignored until min_tokens tokens exist, like EOS. vLLM uses
      <= min_tokens; we use the same bound as the EOS mask.
  - **Streaming.** `next_chunk(finished)` holds back max(len(stop)) - 1 characters unless
    include_stop_str_in_output.
  - **Finishing a request.**
    - `stop_token_ids` are checked on ids in Scheduler.update (also with ignore_eos) and are
      masked by min_tokens.
    - A stop string found after update finishes the request through the new
      `Scheduler.finish`, so its blocks return at once. If the same token also hit
      max_new_tokens, reason "stop" wins.
    - The EOS or stop token's own text is left out unless include_stop_str_in_output (vLLM).
    - New fields: `Request.text`, `Request.stop_reason`; `SamplingParams.stop`,
      `stop_token_ids`, `include_stop_str_in_output`, `skip_special_tokens` (default True,
      vLLM's default).
  - **Tests.**
    - Turkish, emoji and CJK texts in natural and byte-split tokenization: joined chunks ==
      full decode, no U+FFFD.
    - The prefix/read-offset reference gives the same text as DecodeStream after every token.
    - 5 stops x every character split plus a byte split, with and without include: stops on
      the completing token, and nothing shown is ever cut.
    - Earliest wins, a cut inside one token, min_tokens, the stop-terminated token.
    - Engine: stop string cuts the text and frees the blocks; stop_token_ids; min_tokens
      masks them; streaming Turkish chunks with 3 requests in flight.
    - Mutants caught: narrow search window, no hold-back, first-listed wins (needed a new
      same-chunk case), stop-token text kept, engine not freeing blocks.
  - **Cost.**
    - CPU: 0.94 µs per token without stops, 1.38 µs with 2 stops.
    - serving_bench --text, every request detokenized with a never-matching stop:
      - C=1: 97.1 tok/s vs 97.2 tok/s, ITL p50 10.14 ms.
      - C=64: 1775.9 tok/s vs 1779.9 tok/s (-0.2%), ITL p50 17.73 vs 17.68 ms.
- 2026-12-19, sub-step 6 (structured output, XGrammar 0.2.9):
  - **Install.** `xgrammar==0.2.9`, the only new package (its dependencies were already in
    the venv). Pinned in pyproject, uv.lock and requirements.lock.
    - Importing it takes 3.9 s (tvm_ffi and transformers), so it is imported lazily on the
      first structured request.
  - **sm_120.**
    - XGrammar's CUDA mask kernel is JIT-built through torch's C++ extension builder, which
      fails here. The Triton backend works: 135 µs at R=64 fp32. torch_native takes 980 µs.
      We call backend="triton" explicitly.
  - **`qengine/sampling/structured.py`.**
    - GrammarBackend: TokenizerInfo built from our tokenizers.Tokenizer (same decoded vocab as
      AutoTokenizer, tested), with both EOS ids as stop tokens.
    - The compiler caches grammars by their text.
    - BatchGrammarMatcher runs single-threaded: 45 µs at R=64 vs 120 µs with 4 threads
      (measured).
    - The pinned bitmask covers [R, ceil(V/32)]; apply uses indices=grammar rows.
  - **Engine flow.**
    - Forward (queued) -> fill the masks on the CPU -> async copy -> the sampler applies them
      on its fp32 copy, before penalties -> after the host sync, accept_token. A rejected token
      raises, because it would be a bug.
    - matcher.is_terminated() finishes the request even with ignore_eos.
    - min_tokens together with a grammar is rejected (after completion only EOS is legal).
    - Raw logprobs are computed before the mask.
  - **Tests.**
    - 210 generations at T=1.0 over 5 pydantic schemas (nested, enums, arrays, nullable) and 2
      regexes, mixed with 8 free requests: all 210 valid, all finished on EOS.
    - Valid under 16 preemptions; ignore_eos; EBNF.
    - Padding ids (>= 151,669) are never allowed, and after completion only the EOS ids are.
    - The mask kernel matches an unpacked reference; untouched rows stay untouched.
    - The sampler never draws a masked token on its greedy, full, top-k, seeded and penalty
      paths.
    - Mutants caught: mask not applied, wrong rows, no accept, default stop ids, no finish at
      completion.
    - Test-design fix: the preemption test's pool went from 121 to 51 blocks, because 121 gave
      0 preemptions and the guard caught it.
  - **Cost.** `benchmarks/structured_bench.py`, Qwen3-1.7B with CUDA graphs, AC power; median
    decode-only step, interleaved, 5 rounds.

    | C | free | json (overlap) | json_sync (no overlap) |
    |---|---|---|---|
    | 1 | 10.15 ms | 10.21 ms (+0.6%) | 10.42 ms (+2.6%) |
    | 16 | 10.95 ms | 11.15 ms (+1.8%) | 11.82 ms (+7.9%) |
    | 64 | 12.62 ms | 13.57 ms (+7.6%) | 15.53 ms (+23.1%) |

    - The criterion (JSON ITL within 10%) holds at every C, and the overlap saves 2-15 points.
    - Open: the rest at C=64 is the fp32 logits copy, the mask, and accept_token per row on
      the CPU.
- 2026-12-19, sub-step 7 (benchmarks, profile, docs):
  - **First `benchmarks/sampling_bench.py` run** (engine, CUDA graphs), B=64 vs greedy:
    - Qwen3 settings +2.8%: within the 5% criterion.
    - Top-p without top-k +8.9%: over the criterion. Temperature only +5.9%, min-p +11.2%.
  - **Cause, from the profiler at R=64.**
    - The full path's preparation took three torch kernels: an fp32 copy (146 µs), x / T
      (244 µs) and softmax (~360 µs).
    - FlashInfer's fused call also ran a radix top-k mask for k = V (257 µs).
  - **Fix (delegated "most correct" choice).**
    - One Triton kernel, `qengine/kernels/softmax.py`: temperature softmax with the min-p cut,
      producing renormalized fp32 probabilities.
    - Then `top_p_sampling_from_probs` when no row has top-k, otherwise
      `top_k_top_p_sampling_from_probs`.
    - New B=64 numbers: temperature only +1.5%, top-p +1.8%, min-p +1.7%. The criterion now
      holds for every top-k/top-p mode.
  - **Bug found by the existing structured test.**
    - A block that is all -inf (grammar mask) made the online softmax compute
      exp(-inf - -inf) = NaN.
    - Guarded in the new kernel and in the logprobs kernel (shift by 0); new kernel tests cover
      it.
    - Mutants caught: no guard, no renormalization after min-p, min-p ignored.
    - Test-design note: the "same kept set" check is made only where fp32 can represent the
      probability. At T = 0.1 the fp64 reference has 1e-260 values that are 0 in fp32.
  - **Profile and serving.**
    - nsys view of the sampler: `scripts/profile_sampling.py`.
    - Serving with Qwen3 sampling: -1.1% to -1.5% vs phase 3 greedy at C = 1..64.
  - **Open items** are carried to `docs/phase-4.md`:
    - penalties at B=64 (fp32 topk);
    - seeded path extras;
    - the duplicate topk for logprobs;
    - CPU accept_token;
    - synchronous grammar compile.

## 9. Progress and handoff (updated 2026-12-19: phase 4 COMPLETE)

### Done (one commit each)

| Sub-step | Commit | What |
|---|---|---|
| plan | 21a27cb | this plan, approved (xgrammar 0.2.9 approved) |
| 1 | 87022e3 | `qengine/sampling/`: SamplingParams, Sampler (greedy, top-k path, full-vocab path); `qengine/__init__` sets the venv CUDA env; `nvidia-curand==10.4.2.66` |
| 2 | cc950af | seeded sampling: `qengine/kernels/seeded_sampling.py` |
| 3 | 7383c2f | penalties and min_tokens: `qengine/kernels/penalties.py`, slot pool, bit-identical to HF |
| handoff | 38cfcfb | notes |
| 4 | 540709f | raw logprobs: `qengine/kernels/logprobs.py`, `qengine/sampling/logprobs.py` |
| 5 | ca54a7a | detokenization and stop strings: `qengine/tokenizer/detokenizer.py`, `Scheduler.finish`, stop_token_ids |
| 6 | 8b14ebb | XGrammar structured output: `qengine/sampling/structured.py`, mask filled during the forward pass |
| 7 | 2f77031 | fused temperature-softmax + min-p kernel (`qengine/kernels/softmax.py`), benchmarks, nsys profile, `docs/phase-4.md`, BENCHMARKS, demo |

- Every success criterion in section 6 is met (table in `docs/phase-4.md` and BENCHMARKS).
- Full suite: 413 passed.
- The phase-end questions were asked and their answers shown on 2026-12-19.
- **Next: phase 5 (API server), only when the user says "Faz 5'e başla"**, starting with
  `docs/phase-5-plan.md`.

### Engine API at the end of phase 4

- `LLMEngine(model, eos_token_ids, ..., tokenizer=None)`. With a tokenizer, every request
  gets an IncrementalDetokenizer; stop strings and structured output need one.
- `SamplingParams` fields:
  - generation: max_new_tokens, ignore_eos, temperature, top_k, top_p, min_p, seed;
  - penalties: repetition_penalty, frequency_penalty, presence_penalty, min_tokens;
  - stopping and text: stop, include_stop_str_in_output, stop_token_ids, skip_special_tokens;
  - structured output: json_schema / regex / grammar;
  - outputs: logprobs, keep_logits.
- `Request` fields:
  - `output_ids`, `text`;
  - `finish_reason`: eos / stop / length / max_model_len;
  - `stop_reason`, `logprobs` (a list of TokenLogprob);
  - `detok.next_chunk(finished)` for streaming.
- Step order:
  1. forward (async);
  2. grammar fill on the CPU;
  3. Sampler: mask, penalties, min_tokens, then the path;
  4. raw logprobs;
  5. tokens.tolist() (the sync);
  6. accept_token;
  7. scheduler.update;
  8. finish on a terminated grammar;
  9. detokenize and check stop strings (`Scheduler.finish`);
  10. `sampler.release`.

### Open items carried to phase 5+ (also in `docs/phase-4.md`)

1. Penalties at B=64: +10.6% (fp32 torch.topk 700 µs).
2. Seeded rows at B=64: +5.4%. A wasted full argmax and gather; the race uses one SM per row;
   seeded top-p without top-k does a full sort.
3. Logprobs repeat the sampler's topk; Python tuple building in `to_host`.
4. Structured output at C=64: +7.6%. The fp32 copy, the mask, and accept_token per row on the
   CPU; grammar compile is synchronous in add_request.
5. Phase 5 topics:
   - move detokenization and stop strings to the API process (vLLM V1 design);
   - reasoning parser / structural tags (`<think>` before a JSON grammar);
   - prompt logprobs, if `echo` is needed.

### Practical notes

- **Import order.** `import qengine` (any module) before anything that imports flashinfer.
  Scratch scripts that import flashinfer directly would cache /usr/local/cuda (13.3); a
  regression test guards qengine itself.
- **JIT cache.** FlashInfer's cache is `~/.cache/flashinfer/0.7.7/120f/cached_ops`. Every
  `build.ninja` must say `cuda_home = .../.venv/cuda-13.2`.
- **Mutant checks.** Copy the file to the scratchpad, mutate it, run the tests, copy it back,
  and `cmp` it. This was done for every sub-step.
- **Penalty exactness.** The reciprocal of rep comes from the host in double, and the kernel
  runs with `enable_fp_fusion=False`.
