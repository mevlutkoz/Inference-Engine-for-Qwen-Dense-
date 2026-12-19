# Phase 4: Sampling and structured output

## Summary (3 sentences)

Each request now carries its own generation settings: temperature, top-k, top-p, min-p, a
seed, repetition/frequency/presence penalties, min_tokens, stop strings and stop token ids,
logprobs, and a JSON schema, regex or EBNF grammar. One batch can mix all of them, and their
GPU work is batched. Text streams out incrementally without half characters. Every parameter
is tested against a reference (chi-square for distributions, bit-exact for penalties, 1e-5 for
logprobs, 100% validity for grammars). With Qwen3's recommended settings, sampling costs 0.7%
of a decode step at bs=1 and 2.6% at B=64.

## Problem: what was missing before this phase?

Phases 1-3 only did greedy decoding (argmax), returned token ids and stopped on EOS or
max_new_tokens. A real service needs more:

- **creative sampling**, with each request's own settings;
- **reproducibility** (seeds);
- **protection against loops** (penalties);
- **control** (stop strings, min_tokens);
- **scores** (logprobs);
- **machine-readable output** that is guaranteed to parse (JSON schema);
- **streaming text** that never shows a broken character such as "�".

## Idea: how did we solve it?

Everything happens between "the logits are ready" and "the host reads the tokens". After the
sync, the host-side steps run (accept, detokenize, stop strings):

```
 forward (CUDA graph) --> logits [R, 151936] bf16
        |                           (CPU, overlapped: grammar bitmasks for this step's rows)
        +--> raw logprobs           log_softmax of the model's logits (if asked)
        +--> fp32 copy, only if needed:
        |      grammar bitmask      -inf where the grammar forbids
        |      penalties            repetition / frequency / presence (slot counts on the GPU)
        |      min_tokens           EOS and stop_token_ids = -inf
        +--> draw, chosen per batch:
               all greedy      -> argmax                                    (phases 1-3 path)
               top-k path      -> torch.topk(k_max) -> T, min-p, top-p on [R, k] -> draw
               full path       -> fused softmax(x/T) + min-p (ours) -> FlashInfer sort-free draw
               seeded rows     -> exponential race keyed by (seed, output index) (ours)
        --> tokens.tolist()  (the one sync per step)
        --> grammar accept, detokenize (DecodeStream), stop strings, stop ids -> finish/free
```

Three intuitions carry the phase:

- **Sampling = rolling a weighted die.** Temperature changes the weights. top-k, top-p and
  min-p remove faces of the die. A seed fixes the roll. Penalties lower the weights of faces
  that already came up. A grammar removes every face that would break the format.
- **Never touch what nobody asked for.** Rows that are greedy, unpenalized, unconstrained or
  without logprobs run exactly the phase-3 path, so an all-greedy batch is still a single
  argmax.
- **The CPU can work while the GPU computes.** The grammar mask for the token being computed
  depends only on tokens that were already accepted, so the CPU fills it during the forward
  pass.

## Alternatives and SOTA

| Topic | Options | SOTA / who | Ours |
|---|---|---|---|
| Top-k/top-p | sort + cumsum (HF); **sort-free rejection sampling** (FlashInfer) | vLLM V1, SGLang: FlashInfer | FlashInfer sort-free from probs; top-k path (torch.topk, then [R, k]) when k <= 1024 |
| Draw | noise-based (Gumbel / exponential race) vs inverse CDF | vLLM: exponential race; FlashInfer: inverse CDF | inverse CDF for unseeded rows (fp32 noise under-samples the tail, measured); 64-bit noise race for seeded rows |
| Seeds | per-request torch.Generator (vLLM); Philox per row (FlashInfer, row-index dependent) | vLLM V1 | Philox keyed by (seed, output index): same tokens in any batch and after preemption |
| Penalties | rebuild counts per step; incremental counts | vLLM: per-step bincount | incremental GPU slots, bit-exact to HF |
| Logprobs | raw vs processed; full log_softmax matrix | vLLM V1: raw | raw, one-pass logsumexp + rank kernel, no [R, V] matrix |
| Detokenization | prefix/read offsets (vLLM V0, TGI); **DecodeStream** (Rust) | vLLM V1 | DecodeStream, cross-checked against our offset reference |
| Stop strings | search the whole text; **search new text + tail, hold back** | vLLM V1 | the same, with the earliest match winning |
| Grammar | outlines (FSM), llguidance (Earley), **XGrammar (PDA, precomputed context-independent tokens)** | vLLM, SGLang, TRT-LLM default | XGrammar 0.2.9, masks filled while the forward pass runs |

## Decisions we made and why

1. **Inverse CDF instead of noise-based draws for unseeded rows.**
   - torch's fp32 `exponential_()` never goes below 2^-24 (measured over 1e8 draws), so
     argmax(p / E) almost never picks tokens with p < 6e-8 x p_max.
   - On a 150k-token tail this lost 3/4 of the tail mass: 36-42 draws vs 148 expected.
   - Inverse CDF over the probabilities has no such floor.
2. **Our own kernel for seeded rows.**
   - FlashInfer's per-row Philox state depends on the row index, so the same seed in another
     batch slot gives a different token (measured).
   - Our race uses 64-bit noise keyed by (seed, output index), so the token depends only on
     the request.
3. **Thresholds in logit space keep ties** (HF semantics) on the seeded path, so the kept set
   depends only on the values, never on tie-breaking order.
4. **Incremental penalty counts.** Rebuilding the counts from Python lists every step costs
   milliseconds at B=64. A slot per request is built once and +1'd on the GPU, and it survives
   preemption.
5. **Repetition penalty bit-exact to HF, not vLLM.**
   - HF's `x / rep` is torch's `x * fp32(1/rep)`, with the reciprocal taken in double. True
     division differs by 1 ulp on 23% of values.
   - FMA contraction is turned off in the kernel.
6. **No full [R, V] log_softmax for logprobs.** logprob = x_t - logsumexp, and rank = 1 +
   #{x > x_t}, both in one pass: 1067 -> 37 µs at R=64.
7. **One fused temperature softmax + min-p kernel on the full path** (sub-step 7).
   - It replaced an fp32 copy, a division and torch.softmax (three full passes), plus a radix
     top-k mask that FlashInfer ran even for k = V.
   - Decode step at B=64 vs greedy: +5.9% -> +1.5% (temperature only), +8.9% -> +1.8% (top-p),
     +11.2% -> +1.7% (min-p).
8. **XGrammar, with the mask filled during the forward pass.**
   - At C=64 the overlap cuts the JSON overhead from +23.1% to +7.6%.
   - Its CUDA apply kernel does not JIT-build here, so we use its Triton kernel.
   - The import takes 3.9 s, so it is lazy.
9. **No prompt priming for detokenization.** Qwen3's ByteLevel decoder is context-free
   (tested: decode(prompt + out) == decode(prompt) + streamed out).

## Code tour: which file does what?

### `qengine/sampling/params.py`

`SamplingParams` holds every per-request knob and validates it. The defaults are "greedy, no
filters", so phase 1-3 calls behave as before.

### `qengine/sampling/sampler.py`

`Sampler.__call__(logits, params, steps, requests, bitmask)`:
- the fp32 copy with mask, penalties and min_tokens, only when a row needs it;
- then the draw, on one of four paths;
- then the penalty counts get the new tokens on the GPU.

The top-k path in a few lines:
```python
vals, idx = torch.topk(logits, k_max, dim=-1, sorted=True)
x = vals.float().div_(temperature.unsqueeze(1))
x.masked_fill_(cols >= top_k.unsqueeze(1), float("-inf"))
probs = torch.softmax(x, dim=-1)
...                                   # min-p: probs < min_p * probs[:, :1]; top-p: cumsum
local = fis.sampling_from_probs(probs, generator=self.generator).long()
```

### `qengine/kernels/softmax.py`

The fused softmax with temperature and min-p cut, using an online max/sum. A block that is all
-inf is guarded:
```python
m_new = tl.maximum(m, tl.max(z, axis=0))
m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)   # all -inf block: no NaN
s = s * tl.exp(m - m_safe) + tl.sum(tl.exp(z - m_safe), axis=0)
```

### `qengine/kernels/seeded_sampling.py`

The exponential race:
```python
u = r_hi * 2^-32 + r_lo * 2^-64                 # 64 random bits, not 24
e = -log1p(-u)                                  # Exp(1)
score = (x - x0) * inv_t - log(e)               # argmax over x >= threshold
```

### `qengine/kernels/penalties.py`

The penalty kernel; its key lines are:
```python
seen = (c > 0) | (in_prompt != 0)
x = tl.where(seen, tl.where(x > 0, x * inv_rep, x * rep), x)
x = x - freq * c.to(tl.float32)
x = x - tl.where(c > 0, pres, 0.0)
```

### `qengine/kernels/logprobs.py` and `qengine/sampling/logprobs.py`

The logsumexp and rank kernel, and `TokenLogprob(token_id, logprob, rank, top)`.

### `qengine/sampling/structured.py`

- `GrammarBackend`: the tokenizer info with both EOS ids, a cached compiler, and the pinned
  bitmask.
- `apply_bitmask`: XGrammar's Triton kernel.

### `qengine/tokenizer/detokenizer.py`

`IncrementalDetokenizer`: DecodeStream, the stop-string search, and the hold-back.
```python
at = self.text.find(s, max(0, len(self.text) - len(chunk) - len(s) + 1))
...
end = len(self.text) if finished else max(self._sent, len(self.text) - self._hold)
```

### `qengine/engine/llm_engine.py`

The step: launch the forward pass, fill the grammar masks, sample, compute logprobs, sync,
accept, update the scheduler, finish requests on a completed grammar, detokenize and check
stop strings (`Scheduler.finish` frees the blocks). Then release the penalty slots of finished
requests.

### `qengine/engine/scheduler.py`

`stop_token_ids` in `update`, plus `finish(req, reason)`.

### Benchmarks and scripts

- `benchmarks/sampling_bench.py`, `structured_bench.py`, `sampler_bench.py`, and
  `serving_bench.py --sampling qwen3 / --logprobs N / --text`.
- `scripts/profile_sampling.py`: the nsys view.
- `scripts/demo_phase4.py`.

## How the pieces interact (flow diagram)

```
add_request(prompt, SamplingParams)
   |  tokenizer? -> IncrementalDetokenizer        grammar? -> GrammarMatcher (compiled, cached)
   v
step():  schedule --> runner.forward (async) ---------------------------------+
           |                                                                  |
           +-- CPU: matcher.fill -> pinned bitmask -> async H2D              |
           |                                                                  v
           +-- Sampler: [mask, penalties, min_tokens] -> path -> tokens  <-- logits
           +-- compute_logprobs(raw logits, tokens)
           +-- tokens.tolist()   (sync)
           +-- matcher.accept_token; Sampler.counts += 1 (GPU)
           +-- scheduler.update: EOS / stop_token_ids / length -> finish -> free blocks
           +-- grammar terminated -> finish ("eos")
           +-- detok.update -> stop string? -> cut text, finish ("stop") -> free blocks
           +-- Sampler.release(finished)
stream:  r.detok.next_chunk(finished)   (holds back len(longest stop) - 1 characters)
```

## Measurements (before/after table)

All runs on Qwen3-1.7B, AC power, CUDA graphs. Medians of 5 interleaved rounds.

**Decode step in the engine vs all-greedy** (`benchmarks/sampling_bench.py`, after the fused
softmax):

| mode | B=1 | B=16 | B=64 |
|---|---|---|---|
| greedy | 9.97 ms (100.3 tok/s) | 10.67 ms | 12.25 ms (5225 tok/s) |
| temperature 0.7 | +0.7% | +0.8% | +1.5% (was +5.9%) |
| top-p 0.9 | +0.8% | +0.8% | +1.8% (was +8.9%) |
| min-p 0.05 | +0.9% | +1.0% | +1.7% (was +11.2%) |
| **Qwen3 (T 0.6, k 20, p 0.95)** | **+0.7%** | +1.0% | **+2.6%** |
| Qwen3 + seed | +2.1% | +2.8% | +5.4% |
| Qwen3 + presence 1.5 / repetition 1.05 | +1.4% | +2.6% | +10.6% |
| Qwen3 + 5 logprobs | +1.7% | +2.9% | +5.8% |

**Structured output** (`structured_bench.py`, JSON schema, decode step vs unconstrained):

| C | with overlap | without overlap |
|---|---|---|
| 1 | +0.6% | +2.6% |
| 16 | +1.8% | +7.9% |
| 64 | +7.6% | +23.1% |

**Serving** (`serving_bench.py`, closed loop, 128 output tokens):

| C | phase 3 greedy | phase 4 greedy | phase 4 Qwen3 sampling | +20 logprobs | + detok and stop |
|---|---|---|---|---|---|
| 1 | 97.4 tok/s | 97.2 | 96.3 (-1.1%) | 96.0 | 97.1 |
| 4 | 354.9 | | 350.7 (-1.2%) | | |
| 16 | 1041.9 | | 1029.9 (-1.2%) | | |
| 64 | 1782.1 | 1779.9 | 1755.7 (-1.5%) | 1719.7 | 1775.9 |

Peak VRAM: 5.91-5.99 GiB.

**Kernel time at B=64 with real logits** (`scripts/profile_sampling.py`):

| mode | GPU µs per call | biggest kernels |
|---|---|---|
| greedy | 29 | argmax |
| temperature only | 207 | fused softmax (ours) 177, inverse CDF 29 |
| top-p | 284 | fused softmax 194, FlashInfer top-p 90 |
| Qwen3 | 241 | torch.topk 211 |
| Qwen3 seeded | 585 | topk 227, race (ours) 199, argmax 72, gather 63 |
| Qwen3 + penalties | 1260 | fp32 topk 700, penalty kernel (ours) 370, fp32 copy 117 |
| Qwen3 + 5 logprobs | 509 | topk 438 (twice), logsumexp+rank (ours) 36 |

**Success criteria** (plan section 6):

| criterion | target | measured |
|---|---|---|
| every parameter tested | yes | chi-square (9 unseeded + 9 seeded cases, p > 1e-3, >= 100k draws), bit-exact penalties, logprobs 1e-5 |
| seeds | identical across runs; in batch-invariant mode identical alone, batched and preempted | yes (tests and demo --batch-invariant) |
| streaming | joined == full decode, no U+FFFD | yes: Turkish, emoji, CJK, byte-split |
| stop strings | found at every split | yes, 5 strings x every split, with and without include |
| structured output | 100% valid of >= 200 at T=1.0 (5 schemas, 2 regexes) | **210/210** |
| greedy bs=1 | >= 97.7 tok/s | 100.3 tok/s (engine decode step 9.97 ms) |
| top-k/top-p bs=1 | <= 3% | +0.7% (Qwen3), +0.8% (top-p only) |
| top-k/top-p B=64 | <= 5% | +2.6% (Qwen3), +1.8% (top-p only) |
| JSON ITL bs=1 | <= 10% | +0.6% |
| full suite | green | 413 passed |

## Try it yourself (commands)

```
uv run python scripts/demo_phase4.py                    # 5 demos: settings, penalties, streaming+stop, logprobs, JSON
uv run python scripts/demo_phase4.py --batch-invariant  # the seed check is exact
uv run python benchmarks/sampling_bench.py              # cost of each sampling mode at B=1/16/64
uv run python benchmarks/structured_bench.py            # JSON overhead, overlap on/off
uv run python scripts/profile_sampling.py record && uv run python scripts/profile_sampling.py kernels
uv run pytest tests/test_sampler.py tests/test_seeded_sampling.py tests/test_penalties.py \
    tests/test_logprobs.py tests/test_detokenizer.py tests/test_structured.py -q
```

## Open questions / known limitations

1. **Penalties at B=64 cost +10.6%.** The penalized logits are fp32, so torch.topk runs a
   32-bit radix select (700 µs vs ~210 µs on bf16). Options:
   - a fused penalty + top-k candidate kernel;
   - applying the penalties only to a wide candidate set.
2. **Seeded rows at B=64: +5.4%.**
   - A full argmax (72 µs) runs even when every row is seeded, plus a 63 µs gather.
   - The race walks a whole row in one program (one SM at R=1).
   - Seeded top-p without top-k pays a full sort.
3. **Logprobs repeat the sampler's top-k** (two topk calls). The sampler's top-k candidates
   could be reused when there are no penalties. Building 64 x 20 Python tuples per step also
   costs time on the CPU.
4. **Structured output at C=64: +7.6%** even with the overlap. What remains is the fp32
   copy, the mask, and one accept_token call per row on the CPU. Grammar compilation is
   synchronous in add_request (9 ms for a small schema, cached after that); vLLM compiles in
   a thread pool.
5. **Seeds in the default mode.** The same seed gives the same tokens only when the logits
   are identical. In the default mode, the batch's bf16 numerics can tip a near-tie (shown by
   the demo); batch-invariant mode makes it exact.
6. **Out of scope.**
   - Prompt logprobs.
   - A grammar that allows a free `<think>` block first (phase 5: reasoning parser,
     structural tags).
   - Moving detokenization to the API process (phase 5).
   - Grammar rollback for speculative decoding (phase 7).
