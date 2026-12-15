# Phase 1 plan: reference model (the correctness foundation)

Status: **approved** (2026-12-12), **completed** (2026-12-15)

## 1. What will we do in this phase?

We write Qwen3 from scratch in plain, readable PyTorch: config reader, safetensors loader,
every layer (embedding, RMSNorm, RoPE, QK-Norm, GQA attention, SwiGLU MLP, LM head),
the tokenizer with the chat template, and a simple greedy generation loop without a cache.
Then we prove, with tests, that it produces the same results as HF `transformers`.

## 2. Why is it needed?

Phase 0 gave us a working environment and reference numbers, but the only thing that can run
Qwen3 is HF. Every optimization in phases 2-7 (KV cache, fused kernels, CUDA graphs, paging,
quantization, speculative decoding) changes *how* the model is computed. Without our own model
that is proven equal to HF, we could not tell an optimization from a bug. Phase 1 builds that
ground truth. Speed does not matter here (it will be slow: no KV cache, every step recomputes
the whole sequence; we will measure and explain this).

## 3. Options and SOTA

| Topic | Option | Who uses it | Pros | Cons |
|---|---|---|---|---|
| Model code | **Own plain PyTorch modules** | nano-vllm, gpt-fast, vLLM (own model files) | Full control, every line understood | We must match HF details exactly |
| | Wrap HF modules | quick prototypes | Correct for free | Learns nothing; HF code is not built for paged KV / fusion |
| Weight loading | **`safetensors.safe_open` (mmap), tensor by tensor to GPU** | vLLM, SGLang, nano-vllm | Low peak RAM, no pickle (safe), strict name mapping | Name mapping written by us |
| | `safetensors.torch.load_file` | simple scripts | One call | Loads the whole file into RAM first |
| | `torch.load` (pickle) | old checkpoints | | Unsafe (arbitrary code), not our format |
| Attention (phase 1) | **Explicit `softmax(QK^T/sqrt(d) + mask)V` in fp32 softmax** | reference implementations | Readable; mirrors HF eager | Slow, O(n^2) memory |
| | `F.scaled_dot_product_attention` | HF sdpa | Fast | Hides the math; replaced by FlashInfer in phase 2 anyway |
| Tokenizer | **HF `tokenizers` library + `tokenizer.json`** | vLLM, SGLang (via HF), llama.cpp has its own | Exact same BPE as the model, Rust speed | Not written by us (BPE itself is not our learning goal) |
| | Own BPE implementation | educational repos | Learning | Slow, risky, off-topic for an inference engine |
| Chat template | **Render the model's own Jinja template (`tokenizer_config.json`) with `jinja2`** | vLLM, SGLang, HF | Byte-identical to HF, supports every model option (`enable_thinking`, tools) | Need a small Jinja environment setup |
| | Hand-written Python template | some small engines | No Jinja | Easy to diverge silently (thinking tags, system prompt, tools) |
| Correctness reference | **HF `transformers`, `attn_implementation="eager"`** | - | Same op order as ours; deterministic | Slow (fine for tests) |

**SOTA note:** production engines (vLLM, SGLang) all use their own model code + safetensors mmap
loading + the HF tokenizer + the model's Jinja chat template. That is what we do too.

## 4. Our choices and why

- Own modules, one file per layer, written to **mirror HF's operation order and dtype casts**
  (e.g. RMSNorm: fp32 math -> cast to input dtype -> multiply by weight; RoPE: inv_freq, angles,
  cos/sin in fp32, cast to model dtype at the end; softmax in fp32 then cast). Mirroring the order
  is what lets bf16 results match almost bit for bit.
- Strict loader: every file tensor must map to a parameter and every parameter must be loaded,
  otherwise it raises. `tie_word_embeddings` decides whether `lm_head` shares the embedding.
- Architecture values only from `config.json` (never `hidden_size // num_heads`).
- `tokenizers` + `jinja2` (both already installed with transformers: **no new dependency**).
- Tolerances are fixed **before** we see our results (below), and never loosened later.

## 5. Sub-steps

Each sub-step: explain -> code -> tests -> commit. The 25 pitfalls from the user's checklist are
turned into tests from the start (mapping in section 7).

1. **Config + strict weight loader.** `qengine/config.py` (typed dataclass from `config.json`, checks
   `model_type`, `attention_bias`, `hidden_act`), `qengine/model/loader.py` (safe_open, exact name
   mapping, missing/unexpected names raise, tie handling, bf16, no fp32 copies).
2. **Small layers, each tested against the HF module with the same weights:** embedding, RMSNorm,
   RoPE (NeoX half-rotation), SwiGLU MLP, LM head. `qengine/model/layers/`.
3. **Attention + decoder layer + full model.** QK-Norm (per head, before RoPE), GQA with
   `repeat_interleave`, scale `1/sqrt(head_dim)`, causal mask, fp32 softmax. `qengine/model/qwen3.py`.
   Plus the **layer-by-layer comparison tool** `scripts/compare_layers.py` (forward hooks on both
   models, max abs/rel diff per layer).
4. **Model-level correctness tests.** fp32 logic test on Qwen3-0.6B (HF eager, TF32 off, both models
   fit); bf16 tests on Qwen3-1.7B (models loaded *one after another*, results kept on CPU). Prompt
   lengths: 1 token, short (~20), long (~1000). Peak VRAM reported.
5. **Tokenizer + chat template.** `qengine/tokenizer/`: encode/decode, special tokens, no BOS,
   stop tokens from `generation_config.json`, Jinja template byte-identical to HF
   (thinking on/off, system message, multi-turn), Turkish round trip.
6. **Greedy generation without cache + 50-token match test.** If a divergence happens: report the
   top-2 logit gap at that position; if it is below bf16 resolution, call it a near-tie and show
   that fp32 matches at the same position. Measure and explain the speed (why O(n^2) without cache).
7. **Phase wrap-up.** `docs/phase-1.md` with a **Pitfalls** section, demo script, BENCHMARKS,
   glossary, comprehension questions.

## 6. Success criteria and tolerances (fixed now)

| Test | Model / dtype | Criterion |
|---|---|---|
| Per-layer hidden states | 0.6B fp32 (TF32 off, HF eager) | max abs diff <= 1e-4 x max abs value of that layer |
| Final logits | 0.6B fp32 | max abs diff <= 1e-3; argmax identical at every position |
| Final logits | 1.7B bf16 | argmax identical at every position, except positions reported as near-ties (top-2 gap below bf16 resolution); max abs diff reported |
| Greedy, 50 tokens | 1.7B bf16 vs HF eager bf16 (no cache and cached) | identical, or first divergence proven to be a near-tie (definition below) |
| Chat template | all four cases | string identical to HF `apply_chat_template` |
| Full suite | all | `uv run pytest` green, phase 0 tests included |

Why these tolerances: in fp32 both implementations compute the same math, only the order of float
additions inside matmuls can differ, giving errors around 1e-6 relative per op; over 28 layers
1e-4 relative is a safe but still bug-catching bound (a real bug gives errors of order 1e-1 to 1e1).
In bf16 (8-bit mantissa) exact logit equality is not a meaningful criterion; the top-1 token is.

## 7. Pitfall checklist -> sub-step -> test

| # | Pitfall | Sub-step | Test (planned) |
|---|---|---|---|
| 1 | head_dim from config, not hidden/heads (0.6B: 128 vs 64) | 1, 3 | config test on both models; attention shapes on 0.6B |
| 2 | QK-Norm per head ([head_dim] weight), before RoPE | 3 | weight shape test; order test vs HF attention |
| 3 | RoPE NeoX half-rotation, rope_theta from config, fp32 cos/sin, cast point | 2 | cos/sin and rotated q/k bit-equal to HF |
| 4 | Positions start at 0 | 2 | position 0 leaves q/k unchanged (cos=1, sin=0) |
| 5 | GQA with repeat_interleave (kv0,kv0,kv1,kv1...) | 3 | query heads 2i, 2i+1 use kv head i |
| 6 | Scale 1/sqrt(head_dim) from config | 3 | attention vs reference on 0.6B (head_dim != hidden/heads) |
| 7 | Causal mask, fp32 softmax | 3 | future tokens do not change past outputs; softmax dtype check |
| 8 | RMSNorm fp32 math, cast then weight multiply, eps from config | 2 | bit-equal to HF RMSNorm in bf16 |
| 9 | attention_bias checked (Qwen3: none) | 1 | config raises on unsupported bias; no bias params |
| 10 | Residual stream dtype = model dtype | 3 | dtype assertion inside layer test |
| 11 | Linear weight [out, in], x @ W.T | 2 | MLP equal to HF MLP |
| 12 | view on non-contiguous tensors | 3 | non-contiguous input test; review of every view |
| 13 | Strict name mapping both ways | 1 | missing/unexpected tensor raises |
| 14 | tie_word_embeddings true/false, lm_head not random | 1 | tied: same storage; untied: synthetic checkpoint test; lm_head == file tensor |
| 15 | bf16 weights, no fp32 copies | 1 | dtype of every param; memory after load ~= file bytes |
| 16 | Jinja chat template byte-identical (4 cases) | 5 | string equality vs HF |
| 17 | Special tokens are single tokens | 5 | encode `<|im_start|>`, `<|im_end|>`, `<think>` |
| 18 | No BOS added | 5 | first id of encoded text is not bos |
| 19 | All eos ids from generation_config | 5, 6 | stop set == {151645, 151643}; generation stops on either |
| 20 | Turkish round trip | 5 | decode(encode(s)) == s |
| 21 | HF reference uses eager attention, stated in test | 4 | explicit `attn_implementation="eager"` |
| 22 | TF32 off in fp32 tests | 4 | fixture sets and asserts both flags |
| 23 | VRAM: 0.6B for fp32, sequential load for 1.7B | 4 | peak VRAM printed; no OOM |
| 24 | Greedy divergence: near-tie analysis, fp32 confirmation | 6 | test reports gap; no tolerance loosening |
| 25 | Prompt lengths 1 / short / ~1000 | 4, 6 | parametrized tests |

## 8. Memory plan (8 GB)

| Setup | Weights | Fits? |
|---|---|---|
| 0.6B fp32: ours + HF | ~2.4 GB + ~2.4 GB (tied, unique params ~0.6 B) | yes |
| 1.7B fp32: ours + HF | ~6.9 GB + ~6.9 GB | **no** -> fp32 tests use 0.6B only |
| 1.7B bf16: ours + HF | 3.44 + 3.44 GB + activations (fp32 logits of 1000 tokens = 0.6 GB) | too tight -> load one model, run, move results to CPU, free, load the other |

## 9. Change log

**2026-12-15: near-tie definition made precise (sub-step 6).** The plan said "a near-tie that
matches in fp32" without a number. The first implementation used "fp32 gap <= one bf16 step"; it
failed on one prompt (chat_thinking, step 31 vs HF *cached*): in our bf16 run the two candidates
are exactly tied (38.75 = 38.75), HF cached has them one step apart, fp32 has them 0.329 apart,
while the measured bf16-vs-fp32 logit error at that position is up to 0.396 (median 0.106 over
the fp32 top-50 tokens). One bf16 step is the rounding of a single number, not the error
accumulated through 28 layers, so that bound was physically wrong. Final definition (user
delegated the decision): a divergence is a near-tie if (1) the reference's bf16 top-2 gap is
within one bf16 step AND (2) the fp32 gap between the two competing tokens is smaller than the
bf16 error measured at that same position. This is stricter than vLLM's `check_logprobs_close`
(each side's token only needs to be in the other's top-k). Our output vs HF *without* cache is
still required to be identical, and is.
