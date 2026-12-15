# Phase 1: Reference model (the correctness foundation)

## Summary (3 sentences)

We wrote Qwen3 from scratch in plain PyTorch: config reader, strict safetensors loader, every
decoder layer, the tokenizer with the model's own Jinja chat template, and a cache-less greedy
generation loop. Against HF transformers (eager attention) every layer, the logits and 50 greedy
tokens are **bit-identical** in fp32 (Qwen3-0.6B) and bf16 (Qwen3-1.7B), for prompts of 1 to 1000
tokens. Against HF *with* a KV cache two greedy divergences appear, and both are proven near-ties
(bf16 rounding noise), which is the situation phase 2 will face with its own cache.

## Problem: what was missing before this phase?

After phase 0 the only code that could run Qwen3 was HF transformers. Every phase-2+ optimization
(KV cache, fused kernels, CUDA graphs, paging, quantization) changes *how* the model is computed.
Without our own model that is proven equal to a trusted reference, a speedup and a bug look the
same: the model still produces fluent text. Phase 1 builds that ground truth, plus the tools to
compare against it.

## Idea: how did we solve it?

Intuition: build a second copy of the machine from the blueprint, then compare it with the
original **gear by gear**, not just the final output. If both are built with the same steps in
the same order, even rounding errors are identical, so "equal" can mean "equal in every bit".

```
token ids [T]
   │  VocabEmbedding (row lookup)                         [T, 2048]
   ▼
┌───────────────────────────── × 28 layers ─────────────────────────────┐
│ x ─┬─ RMSNorm ─ q/k/v proj ─ QK-Norm ─ RoPE ─ causal attn ─ o_proj ─(+)│
│    └──────────────────────── residual ─────────────────────────────┘ │
│ x ─┬─ RMSNorm ─ gate/up ─ silu(gate)*up ─ down ─────────────────────(+)│
│    └──────────────────────── residual ─────────────────────────────┘ │
└───────────────────────────────────────────────────────────────────────┘
   │  RMSNorm → LM head (same matrix as the embedding: tied)  [T, 151936]
   ▼
logits ── argmax ── next token ── append ── run the WHOLE sequence again (no cache)
```

Every arrow above has a forward hook in the comparison tool; the first row whose difference
jumps is where a bug lives.

## Alternatives and SOTA

| Topic | Option | Who uses it | Pros | Cons |
|---|---|---|---|---|
| Model code | **Own plain PyTorch modules** (chosen) | vLLM, SGLang, nano-vllm, gpt-fast | Full control, ready for paging/fusion | Must mirror HF exactly |
| | Wrap HF modules | prototypes | Correct for free | Learns nothing, not built for paged KV |
| Weight loading | **`safe_open` mmap, tensor by tensor, strict names** (chosen) | vLLM, SGLang | Low RAM, safe format, no silent skips | Name mapping is ours |
| | `load_file` / `torch.load` | scripts / old checkpoints | One call | Whole file in RAM / pickle is unsafe |
| Attention (ref) | **Explicit matmul + mask + fp32 softmax** (chosen) | HF eager | Readable, same op order as HF eager | O(T²) memory, slow |
| | `scaled_dot_product_attention` | HF sdpa | Fast | Different op order (not bit-comparable); replaced by FlashInfer in phase 2 |
| Tokenizer | **HF `tokenizers` + `tokenizer.json`** (chosen) | vLLM, SGLang | Exact model BPE, Rust speed | Not ours (BPE is not the learning goal) |
| Chat format | **Model's Jinja template, HF-identical sandbox** (chosen) | vLLM, SGLang, HF | Byte-identical, thinking/tools for free | Jinja env must mirror HF settings |
| | Hand-written format | small engines | No Jinja | Silent drift (whitespace, think tags, tools) |
| Correctness check (generation) | **Identical, or proven near-tie (bf16 + fp32)** (chosen) | — | Stricter than common practice | Needs an fp32 reference run |
| | Top-k logprob closeness (`check_logprobs_close`) | vLLM tests | Cheap | Looser: accepts any token in the other side's top-k |

## Decisions we made and why

- **Mirror HF's op order and casts exactly.** RMSNorm: fp32 math → cast → multiply by weight
  (the other order changes 26.6% of bf16 outputs, measured). RoPE: `inv_freq` on CPU in fp32,
  angles and cos/sin in fp32, cast at the end. Scale written as `head_dim ** -0.5` (it differs from
  `1/math.sqrt(128)` in the last bit). Result: bit-identical, which is a far sharper test than any
  tolerance.
- **Flat `[T, ...]` layout, no batch dimension.** The layout of paged engines; a batch of ragged
  sequences in phase 3 is just a longer T.
- **Parameter names = checkpoint names.** The strict loader needs no renaming table yet (phase 2's
  fused QKV / gate-up will add one).
- **Build on the meta device, then `to_empty`.** No random init of 1.7 B parameters. `to_empty`
  unties shared parameters, so a tied `lm_head` is detached first and re-tied after.
- **Every unsupported config feature raises** (bias, rope scaling, sliding window, missing
  `head_dim`): a silent mismatch would produce plausible but wrong text.
- **Stop ids from `generation_config.json`** (both 151645 and 151643), not from `config.json`.
- **Near-tie definition (changed during sub-step 6, recorded in the plan's change log):** a
  divergence is accepted only if the bf16 top-2 gap is within one bf16 step AND the fp32 gap is
  below the bf16 error measured at that position.

## Code tour: which file does what?

| File | Role |
|---|---|
| `qengine/config.py` | `Qwen3Config` from `config.json`; refuses unsupported features; `q_size`, `kv_size`, `num_kv_groups` |
| `qengine/model/loader.py` | `load_weights`: mmap, strict two-way name check, shape check, tied `lm_head` verified against the file in chunks, same-dtype copies host→device without a GPU temporary |
| `qengine/model/layers/embedding.py` | `VocabEmbedding` (row lookup), `LMHead` (`x @ W.T`) |
| `qengine/model/layers/rmsnorm.py` | `RMSNorm` with HF's cast order |
| `qengine/model/layers/rope.py` | `RotaryEmbedding` (fp32 `inv_freq`, cos/sin), `rotate_half`, `apply_rope` (NeoX pairing j ↔ j+64) |
| `qengine/model/layers/mlp.py` | `SwiGLUMLP`: `down(silu(gate(x)) * up(x))` |
| `qengine/model/qwen3.py` | `causal_attention`, `Qwen3Attention`, `Qwen3DecoderLayer`, `Qwen3Model`, `Qwen3ForCausalLM`, `build_model` |
| `qengine/model/compare.py` | Hooks, sequential ours/HF runs, `strict_fp32`, diff table, `bf16_ulp`, `argmax_mismatches` |
| `qengine/tokenizer/tokenizer.py` | `Qwen3Tokenizer`: encode/decode, `apply_chat_template`, `eos_token_ids` |
| `qengine/tokenizer/chat_template.py` | Sandboxed Jinja env configured like transformers |
| `qengine/engine/naive_generate.py` | `greedy_generate`: cache-less loop, step timings, optional logits |
| `scripts/compare_layers.py` | CLI: layer-by-layer diff table vs HF |
| `scripts/demo_phase1.py` | Chat demo, optional HF token check |
| `benchmarks/naive_generate.py` | Step time vs context length |

Key snippets:

```python
# qwen3.py: attention core (GQA, scale, mask, fp32 softmax)
k = k.repeat_interleave(groups, dim=1)            # kv0,kv0,kv1,kv1,... (not .repeat!)
scores = torch.matmul(q, k.transpose(1, 2)) * scale
scores = scores.masked_fill(future, float("-inf"))
probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
```

```python
# qwen3.py: attention order inside a layer
q = apply_rope(self.q_norm(q), cos, sin)           # QK-Norm BEFORE RoPE
```

```python
# loader.py: strict both ways
missing    = sorted(expected - file_names)
unexpected = sorted(file_names - expected - extra_tied)
if missing or unexpected: raise WeightLoadError(...)
```

```python
# qwen3.py build_model: keep the tie through to_empty (else +1 copy of the 0.58 GiB matrix)
if cfg.tie_word_embeddings:
    model.lm_head.weight = None
model = model.to(dtype=dtype).to_empty(device=device)
model.tie_weights()
```

## How the pieces interact

```
config.json ──> Qwen3Config ──> Qwen3ForCausalLM (meta) ──to_empty──> GPU params ──load_weights──┐
model*.safetensors (mmap) ──────────────────────────────────────────────────────────────────────┘
tokenizer.json + tokenizer_config.json (chat_template) + generation_config.json (eos ids)
   └──> Qwen3Tokenizer ── messages ──Jinja──> prompt text ──BPE──> ids
                                                                 │
                     greedy_generate: ids ──model(last_only)──> argmax ──append──┐
                                       ▲──────────── until EOS or max ───────────┘
tests: compare.py hooks both models (one after another) ──> per-layer / logits / token checks
```

## Measurements (before/after table)

Correctness (all bit-identical unless stated):

| Check | Setting | Result |
|---|---|---|
| Per-layer, 30 hook points | 0.6B fp32 (TF32 off), 1 / 26 / 1000 tokens | max diff **0** (bound 1e-4 rel) |
| Logits | 0.6B fp32 | max diff **0** (bound 1e-3), argmax equal everywhere |
| Logits | 1.7B bf16, 1 / 26 / 1000 tokens | max diff **0**, argmax equal everywhere |
| 50 greedy tokens vs HF no cache | 1.7B bf16, prompts 1 / 18 / 29 / 972 tokens | **identical** (4/4) |
| 50 greedy tokens vs HF cached | same | 2/4 identical; 2 near-ties: fp32 gap 0.043 vs bf16 error 0.134, and 0.329 vs 0.396 |
| Chat template | 5 cases | string- and id-identical to HF |

Speed of the cache-less loop (1.7B bf16, balanced, 3 warmups, 7 reps, median; ceiling 107.6 tok/s):

| Context | ms / step | tok/s | % of ceiling |
|---|---|---|---|
| 1 | 16.17 | 61.85 | 57.5% |
| 20 | 16.27 | 61.47 | 57.1% |
| 100 | 20.25 | 49.39 | 45.9% |
| 500 | 75.71 | 13.21 | 12.3% |
| 1000 | 191.60 | 5.22 | 4.9% |
| 2000 | 509.74 | 1.96 | 1.8% |

Memory: weights 3.205 GiB in VRAM (= parameter bytes, tied matrix once), load peak +0.06 GiB;
benchmark peak 3.85 GiB (context 2000). Before the loader fixes the load peak was +0.87 GiB.

Why slow: at short context a step costs more than reading the weights (9.3 ms) because of
hundreds of small kernel launches (CPU overhead); at long context every step recomputes all
tokens (compute-bound) and attention grows quadratically (1000 → 2000 tokens: ×2.66 time).

## Pitfalls

The 25-item checklist the user gave before phase 1 was turned into tests from the start.
Status: ✓ = verified by a permanent test.

| # | Pitfall | Status | Evidence (test) | Bug found / fix |
|---|---|---|---|---|
| 1 | `head_dim` from config, not hidden/heads | ✓ | `test_config.py::test_head_dim_is_not_hidden_over_heads_on_0_6b`; all fp32 tests run on 0.6B (128 vs 64) | — (config also refuses a missing `head_dim`) |
| 2 | QK-Norm per head, `[head_dim]` weight, before RoPE | ✓ | `test_attention.py::test_qk_norm_weight_shape`, `test_mutant_rope_before_qk_norm_is_caught`; real checkpoint shapes in `test_loader.py` | — |
| 3 | RoPE NeoX half-rotation, theta from config, fp32 cos/sin, cast point | ✓ | `test_layers.py::test_rope_*` (bit-identical up to position 40959, pairing j ↔ j+64) | — |
| 4 | Positions start at 0 | ✓ | `test_rope_position_zero_is_identity` | — |
| 5 | GQA order kv0,kv0,kv1,kv1 | ✓ | `test_gqa_head_mapping`, mutant `repeat` caught (rel diff 0.98) | — |
| 6 | Scale `head_dim ** -0.5` | ✓ | `test_scale_from_head_dim`, mutant hidden/heads caught (0.069) | **Fixed:** `1/math.sqrt(128)` differs from `128 ** -0.5` in the last bit; now written like HF |
| 7 | Causal mask, fp32 softmax | ✓ | `test_causal_future_does_not_change_past`, mutant no-mask caught (0.44), `test_softmax_runs_in_fp32` | — |
| 8 | RMSNorm fp32 math, cast, then weight; eps from config | ✓ | `test_rmsnorm_bit_identical`, `test_rmsnorm_op_order_matters_in_bf16` (26.6% of elements differ in the wrong order) | — |
| 9 | `attention_bias` checked | ✓ | `test_unsupported_features_raise[attention_bias]`; projections have `bias=False` | — |
| 10 | Residual stream in model dtype | ✓ | `test_bf16_matches_hf` asserts bf16 output | — |
| 11 | Linear weights `[out, in]`, `x @ W.T` | ✓ | `test_mlp_bit_identical`, shape checks on the real checkpoints | — |
| 12 | `view` on non-contiguous tensors | ✓ | `test_non_contiguous_input`; attention output uses `reshape` after `transpose` | — |
| 13 | Strict name mapping both ways | ✓ | `test_loader.py` missing / unexpected / shape tests | — |
| 14 | `tie_word_embeddings` true/false, `lm_head` never random | ✓ | tied: same storage + file copy verified; untied: synthetic checkpoint; NaN-filled params before load | **Fixed:** `to_empty` silently untied `lm_head` (+0.58 GiB on 0.6B fp32); now detached and re-tied |
| 15 | bf16 weights, no fp32 copies | ✓ | `test_build_1_7b_memory_equals_weights`: allocated = parameter bytes, peak +0.06 GiB | **Fixed:** tied check copied the whole matrix + a bool mask (+0.87 GiB peak); now chunked, and same-dtype tensors go host→param directly |
| 16 | Chat template byte-identical | ✓ | `test_chat_template_identical_to_hf` (5 cases incl. tools, thinking off, multi-turn) | — (guard: Jinja's default `tojson` would make the tools prompt 222 instead of 205 tokens) |
| 17 | Special tokens are single ids | ✓ | `test_special_tokens_are_single_ids` | — |
| 18 | No BOS | ✓ | `test_no_bos_added`; tokenizer refuses a config with BOS | — |
| 19 | All EOS ids from `generation_config.json` | ✓ | `test_eos_ids_from_generation_config`, `test_stops_on_either_eos` | — |
| 20 | Turkish round trip | ✓ | `test_turkish_round_trip`, `test_nfc_normalization_is_applied` | — (finding: NFD input comes back NFC) |
| 21 | Reference uses eager attention | ✓ | `run_hf` passes and asserts `attn_implementation="eager"` | — |
| 22 | TF32 off in fp32 tests | ✓ | `strict_fp32()` sets and asserts `fp32_precision == "ieee"` | **Fixed:** mixing the legacy `allow_tf32` read with the new API raises in torch 2.15; only the new API is used |
| 23 | VRAM: 0.6B for fp32, sequential loads | ✓ | peak VRAM printed and asserted < 8 GiB in `test_model_logits.py` | — |
| 24 | Greedy divergence: near-tie analysis + fp32 | ✓ | `test_generate.py` (bf16 gap + fp32 gap vs measured bf16 error) | **Changed:** "fp32 gap ≤ one bf16 step" was physically wrong (bf16 error accumulates over 28 layers: up to 0.396 measured); see plan change log |
| 25 | Prompt lengths 1 / short / ~1000 | ✓ | `test_model_logits.py` (1 / 26 / 1000), `test_generate.py` (1 / 18 / 29 / 972) | — |

Fixes were committed inside the sub-step that found them (sub-steps 3 and 6), each described in
its commit message.

## Try it yourself

```bash
cd qwen3-1.7b
uv run python scripts/demo_phase1.py --prompt "Türkiye'nin başkenti neresi?" --check-hf
uv run python scripts/demo_phase1.py --thinking --max-new-tokens 120
uv run python scripts/compare_layers.py --model models/Qwen3-1.7B --dtype bf16 --tokens 1000
uv run python scripts/compare_layers.py --model models/Qwen3-0.6B --dtype fp32 --tokens 200
uv run python benchmarks/naive_generate.py
uv run pytest -q
```

If your shell has another virtual environment activated, `uv run` ignores it (warning about
`VIRTUAL_ENV`); for `uv pip freeze` pass `--python .venv/bin/python`.

## Open questions / known limitations

- **No KV cache**: generation cost grows with context (5.2 tok/s at 1000 tokens). Phase 2.
- **Unfused, eager PyTorch**: ~16 ms per step even at context 1 (ceiling 9.3 ms). Phase 2.
- **Single sequence only** (no batch); the flat layout is ready for phase 3.
- **Massive activations**: hidden states reach ~7 000 (0.6B) / ~12 000 (1.7B) from layer 2 on.
  Normal for this model family; matters for FP8/NVFP4 in phase 6.
- **bf16 vs a cached computation**: greedy outputs can diverge at near-ties. Phase 2's own cache
  will be checked with the same near-tie rule.
- The 1.7B model itself makes factual mistakes in thinking-off mode (e.g. "capital is İstanbul"
  for one prompt); HF produces the same tokens, so this is the model, not the engine.
