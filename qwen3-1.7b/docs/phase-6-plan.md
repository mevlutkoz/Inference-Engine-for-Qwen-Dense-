# Phase 6 plan: quantization

Status: **approved by the user on 2026-12-30** ("plandaki gibi devam et"), including `pyarrow` (dev
group) and the downloads in section 4.3. Condition: every download (models, datasets, HF caches) goes
inside `models/`, nowhere else.

## 1. What will we do in this phase?

Store the weights in fewer bits:
- **FP8** (8-bit floating point): 1 byte per weight instead of 2.
- **NVFP4** (Blackwell's 4-bit format): half a byte per weight.

Batch-size-1 decode is memory-bound: every token reads all weights once. Fewer bytes per weight means proportionally more tokens per second. It also lets **Qwen3-4B-Instruct-2507** run on this 8 GB GPU; in bf16 its weights alone are 8.04 GB. We will also store the KV cache in FP8, which doubles the number of tokens that fit. The quality cost is measured as numbers, not guessed.

## 2. Why is it needed?

After phase 5 the engine is complete and fast for Qwen3-1.7B: 100.6 tok/s at batch size 1, 93.8% of the 107.6 tok/s ceiling. Three things are missing.

- **The ceiling itself is the limit.** At batch size 1 the GPU reads 3.441 GB of weights per token at 370.2 GB/s (the roofline measured in phase 0). No kernel can beat 9.29 ms per token. The only way past this ceiling is to read fewer bytes: quantization (this phase) or accepting several tokens per read (phase 7, speculative decoding).
- **Bigger models do not fit.** Qwen3-4B-Instruct-2507 is a much stronger model (a newer post-training recipe, 262k context). In bf16 it needs 8.04 GB for weights; the GPU has 8,151 MiB, and the CUDA context and activations come out of that too.
- **The KV cache is the second memory user.** At 144 KiB per token for the 4B model (36 layers × 8 KV heads × 128 × K and V × 2 bytes), the ~2.5 GB left after FP8 weights holds only ~17k tokens. FP8 KV makes that ~34k.

Numbers for this phase (from each model's `config.json`; roofline 370.2 GB/s; LM head kept in bf16 as in the official checkpoints):

| Model | Format | Weights in VRAM | Read per token | bs-1 ceiling | 80% of ceiling |
|---|---|---|---|---|---|
| Qwen3-1.7B | bf16 (today) | 3.44 GB | 3.441 GB | 107.6 tok/s | 86.1 |
| Qwen3-1.7B | FP8 W8A8 | 2.03 GB | 2.032 GB | 182.2 tok/s | 145.8 |
| Qwen3-1.7B | NVFP4 W4A4 | 1.42 GB | 1.415 GB | 261.6 tok/s | 209.3 |
| Qwen3-4B-2507 | bf16 | 8.04 GB | doesn't fit | (46.0 tok/s) | - |
| Qwen3-4B-2507 | **FP8 W8A8** | 4.41 GB | 4.412 GB | **83.9 tok/s** | **67.1** |
| Qwen3-4B-2507 | NVFP4 W4A4 | 2.82 GB | 2.822 GB | 131.2 tok/s | 105.0 |

The formula is checked: the 1.7B bf16 row reproduces phase 0's measured 3.441 GB and 107.6 tok/s exactly.

The LM head (151,936 × 2,560 for the 4B model) stays bf16. It is 0.78 GB, which is 18% of the FP8 read and 28% of the NVFP4 read. Quantizing it too is an option we only measure (section 7).

## 3. Options and SOTA

### 3.1 Weight / activation formats

Abbreviations: `WxAy` = x-bit weights, y-bit activations. "Block scales" = one scale per small group of weights, so a single outlier only hurts its own group.

| Option | What it is | Who uses it | Pros | Cons |
|---|---|---|---|---|
| **FP8 W8A8, block-wise** (128×128 weight blocks, 1×128 dynamic activation groups, E4M3) | DeepSeek-V3's recipe; Qwen ships official checkpoints in it | Qwen official FP8, vLLM, SGLang, TensorRT-LLM | Official checkpoints for both our models; near-lossless; fp8 tensor-core GEMM for prefill | Activations must be quantized every layer (a small kernel); needs a block-scaled GEMM |
| FP8 W8A8, per-tensor / per-channel | One scale per tensor or per output row | RedHatAI "FP8-dynamic", vLLM | Simplest; `torch._scaled_mm` runs it on sm_120 (probe) | Not the official format; slightly worse quality |
| FP8 W8A16 (weight-only) | Weights stored FP8, converted to bf16 inside the GEMM | vLLM on GPUs without FP8 units (Ampere) | No activation quantization; same bytes as W8A8 at batch size 1 | Prefill does not use FP8 tensor cores |
| INT4 W4A16 (GPTQ / AWQ, Marlin kernels) | 4-bit integers, group-128 scales, calibrated | vLLM, SGLang, llama.cpp (Q4) | Mature; calibrated quality; RedHatAI w4a16 checkpoint exists | Kernels (Marlin) not in our stack; prefill in bf16 |
| **NVFP4 W4A4** (E2M1 values, 16-element blocks, E4M3 block scale + FP32 global scale) | Blackwell's native 4-bit tensor-core format | NVIDIA ModelOpt, TensorRT-LLM, vLLM, SGLang on Blackwell | Half of FP8's bytes; 4-bit tensor cores for prefill | Largest quality loss; activations quantized too; only community checkpoints for our models |
| NVFP4 W4A16 | NVFP4 weights, bf16 activations | llm-compressor "NVFP4A16" | Less quality loss than W4A4 | Not native math; prefill in bf16 |

**State of the art (end of 2026):** for Blackwell serving it is FP8 block-wise (official checkpoints) plus NVFP4 W4A4. NVFP4 has become the 4-bit standard on Blackwell. INT4 W4A16 remains the choice on older GPUs.

### 3.2 Kernels: what runs on this sm_120 GPU (probed on 2026-12-30)

Probe: N=6144, K=2560 (the 4B QKV shape), M = 1 and 64. Each kernel's output was compared with exact math on the same quantized operands.

| Kernel | Result on sm_120 | Error |
|---|---|---|
| FlashInfer `gemm_fp8_nt_groupwise` (1×128 act, 128×128 weight scales) | **works** (prebuilt, no compile) | 0.17% (bf16 output rounding) |
| FlashInfer `fp8_blockscale_gemm` | refused: "SM90 only" | - |
| `torch._scaled_mm` block-wise 1×128 / 128×128 | refused: "Invalid scaling configuration" | - |
| `torch._scaled_mm` per-tensor | works | matches FP8 rounding |
| FlashInfer `mm_fp4` (NVFP4, CUTLASS backend) | **works** (prebuilt) | 13.4% vs the *bf16 original* on random data. This mixes FP4 rounding with kernel error; the exact check against dequantized FP4 operands is the first test of sub-step 1. |

**Why we need prebuilt kernels.** Compiling FlashInfer's `gemm_sm120` module locally is not possible on this laptop:
- It bundles 26 CUTLASS source files, and a single compiler process alone exceeds 6 GB of RAM.
- Unlimited parallel builds ran the 30 GB machine out of memory on 2026-12-30 and killed the desktop session.

That is why section 4.3 adds FlashInfer's prebuilt sm_120 kernel cache. From now on, any command that may compile new kernels runs with `MAX_JOBS=1` inside a memory-capped `systemd-run` scope.

### 3.3 KV cache

| Option | Pros | Cons |
|---|---|---|
| bf16 (today) | Exact | 144 KiB/token on 4B |
| **FP8 E4M3, per-tensor scale** | 2× tokens; FlashInfer decode/prefill read FP8 KV natively; vLLM/SGLang default `--kv-cache-dtype fp8` | Small accuracy cost; our fused K/V write kernel must quantize |
| NVFP4 KV | 4× tokens; FlashInfer has kernels | Newest and least proven; bigger loss |

Qwen3's QK-Norm keeps K bounded, which makes FP8 K especially safe. V has no norm; it gets measured.

### 3.4 Getting an NVFP4 checkpoint

| Option | Pros | Cons |
|---|---|---|
| Community checkpoint (e.g. `llmat/…-NVFP4`, `Firworks/…-nvfp4`) | No work | Unknown recipe and quality; trusting a stranger's weights |
| NVIDIA ModelOpt or llm-compressor | The tools vendors use | Heavy new dependencies; calibration of the 4B model needs it in bf16 (8 GB) |
| **Our own quantizer** (`qengine/quant/nvfp4.py`) | Same format and the same default recipe as ModelOpt (max calibration: scale = block amax / 6); no dependency; we understand every bit | We must verify it ourselves (we will, against the reference math and with the quality metrics) |

## 4. Our choice and why

### 4.1 FP8 first, on official checkpoints

The main path is **FP8 W8A8 block-wise on the official `Qwen/Qwen3-1.7B-FP8` and `Qwen/Qwen3-4B-Instruct-2507-FP8`**, with FlashInfer's groupwise GEMM. It is the SOTA format, Qwen publishes it, and it is verified on this GPU.

The 1.7B FP8 model also fits in bf16, so it gives a clean before/after comparison. The 4B model is the phase goal.

For batch-size-1 decode (M = 1) a block-scaled tensor-core GEMM may not be the fastest. We will measure it against FP8 W8A16 (FlashInfer `mm_bf16_fp8`) and, if needed, our own Triton FP8 GEMV. Then we keep the fastest kernel per batch size. vLLM and SGLang also pick the kernel by shape.

### 4.2 NVFP4 second, with our own quantizer

We quantize from the bf16 originals ourselves:
- weights: round-to-nearest with max calibration;
- activations: a global scale per layer, calibrated once on a small text set.

We use the verified FlashInfer `mm_fp4` CUTLASS kernel. One community checkpoint can optionally serve as a cross-check, but we do not depend on it.

### 4.3 Dependencies

- **Approved and installed (2026-12-30):**
  - `flashinfer-jit-cache-sm120f==0.7.7+cu130`: 250 MB of prebuilt FlashInfer kernels for sm_120.
  - The 4 KB `flashinfer-jit-cache` shim that FlashInfer imports to find them.
  - Two `[tool.uv]` settings: `override-dependencies` keeps the shim's other-GPU providers out, and `environments` limits the lock to x86_64 Linux.
- **Approved 2026-12-30:** `pyarrow` in the *dev* group only. It reads the WikiText-2 / GSM8K parquet files for the quality evaluation. Alternative: convert them once somewhere else, but there is no other parquet reader in the venv. Size about 40 MB.
- **Downloads into `models/` (approved 2026-12-30; not committed). Datasets go to
  `models/datasets/`, and HF's own cache is redirected to `models/.hf-home` (`HF_HOME`,
  `HF_XET_CACHE`) so nothing is written outside `models/`:**
  - `Qwen3-1.7B-FP8` (~2.3 GB);
  - `Qwen3-4B-Instruct-2507-FP8` (5.2 GB; it stores the tied LM head twice, and we load it once);
  - `Qwen3-4B-Instruct-2507` bf16 (8.1 GB, on disk only), which serves as the NVFP4 source and the quality reference.

### 4.4 The quality reference for the 4B model

The bf16 4B model does not fit in VRAM. Its reference logits are computed once with HF `transformers` on the CPU in bf16 (8 GB of the 32 GB RAM) and cached on disk. The GPU quantized models are compared against that file.

## 5. Sub-steps

1. **Quantization math and kernels.**
   - `qengine/quant/`: reference quantize/dequantize for FP8 block-wise and NVFP4 in plain PyTorch.
   - Exact tests of both FlashInfer kernels against these references.
   - A GEMM microbenchmark: every linear shape of both models at M = 1, 8, 64, 512, for bf16 cuBLAS vs FP8 groupwise vs FP8 W8A16 vs NVFP4, as % of roofline. The kernel choice per M is made from this table.
2. **FP8 linear layers and the FP8 checkpoint loader.**
   - Read `weight_scale_inv`; concatenate block scales when fusing QKV and gate+up. All N sizes are multiples of 128: we check this and refuse otherwise.
   - Dynamic 1×128 activation quantization, fused into RMSNorm if FlashInfer's `fused_add_rmsnorm_fp8_block_quant` runs here (otherwise our Triton kernel).
   - CUDA-graph safe.
   - Correctness on Qwen3-1.7B-FP8: logits vs a reference that runs the same quantized math in plain PyTorch, plus HF `transformers` on the same checkpoint if its FP8 path runs on sm_120.
3. **Qwen3-4B-Instruct-2507-FP8 end to end.**
   - Load (tied LM head once), memory budget, KV block count.
   - Batch-size-1 decode % of ceiling with an nsys breakdown; the throughput table at C = 1/4/16/64; serving through the phase-5 API.
4. **FP8 KV cache.**
   - E4M3 KV with a per-tensor scale; the fused QK-Norm + RoPE + K/V write kernel writes FP8; FlashInfer attention reads FP8 KV.
   - Capacity before/after; accuracy vs bf16 KV.
5. **NVFP4 weights.**
   - Our quantizer (16-element blocks, E4M3 block scales, FP32 global scale, activation global scale calibration).
   - NVFP4 linear with activation quantization (FlashInfer `nvfp4_quantize` / fused `rmsnorm_fp4quant` if it runs here).
   - Run 1.7B and 4B; measure speed.
6. **Quality evaluation.** For every format, with and without FP8 KV:
   - WikiText-2 perplexity;
   - KL divergence and top-1 agreement vs the bf16 logits (the metric llama.cpp and ModelOpt use for quantization loss);
   - GSM8K accuracy on 200 questions, greedy.
   The result is one table.
7. **Phase end.** `docs/phase-6.md`, demo, BENCHMARKS, glossary, comprehension questions.

## 6. Success criteria

| # | Criterion | How it is measured |
|---|---|---|
| 1 | **Qwen3-4B-Instruct-2507 runs in 8 GB** (FP8), served through the API, with ≥ 8k tokens of KV | Startup log + memory report + an `openai` client test |
| 2 | **4B FP8 batch-size-1 decode ≥ 80% of its ceiling** (≥ 67.1 tok/s of 83.9) | Phase-2 bench method: warmup, ≥ 5 reps, median, AC power |
| 3 | FP8 and NVFP4 kernels match the reference quantized math (tolerance set from bf16 output rounding, stated before measuring) | `tests/test_quant_*.py` |
| 4 | **Quality loss measured and reported** for FP8, NVFP4 and FP8 KV on both models: perplexity, KL divergence, top-1 agreement, GSM8K | Sub-step 6 table |
| 5 | Qwen3-1.7B FP8 and NVFP4 decode faster than bf16; each speed reported as % of its own ceiling | Same bench as criterion 2 |
| 6 | No regression: the full test suite is green, bf16 paths unchanged | `uv run pytest` |

NVFP4 has no speed target here: we do not know yet how fast the CUTLASS FP4 kernel is at M = 1. We will report it honestly, whatever it turns out to be.

## 7. Open questions (decided by measurement during the phase)

- Which GEMM wins at M = 1 for FP8: the block-scaled tensor-core kernel, W8A16, or our own GEMV? (Sub-step 1.)
- Is it worth quantizing the LM head (0.78 GB, 18% of the 4B FP8 read)? We measure the speed gain and the quality cost; the official checkpoints keep it in bf16.
- FP8 KV scale: a constant 1.0 (vLLM's default) or calibrated per layer?

## 8. Change log

- 2026-12-30, sub-step 4 (FP8 KV cache), decisions by measurement (delegated: "SOTA ise yap"):
  - **Scale 1.0 + saturating cast** (vLLM's uncalibrated default; vLLM's cache writes also saturate). Measured on 2,000 tokens of real text, per layer:
    - largest |K|/|V| = 394 (1.7B, layer 0, K), below E4M3's 448;
    - relative E4M3 error 2.6-2.9% in every layer, already the format's normal-range floor.
    So a calibrated per-layer scale would add margin, not accuracy. It is the fallback if sub-step 6 shows a visible loss.
  - **Scope.** The paged cache only (engine, server, quality runs). The phase-2 contiguous `KVCache` (single-user bench path) stays bf16.
  - The batch-invariant attention kernel reads the model dtype, so FP8 KV is refused in that mode.
  - Measured: Qwen3-4B FP8 server KV pool 7,536 → **17,760 tokens** (criterion 1 met).
- 2026-12-30, sub-step 3, open question 1 answered: per-layer GEMM choice. FP8 block-scaled tensor-core GEMM at every M. The bench (sub-step 1) and the engine nsys run agree (GEMMs ~81-91% of the floor depending on the GPU clock).
- 2026-12-30, sub-step 3, found and fixed:
  - **CUDA-graph capture leak.** FlashInfer keeps a 40 MiB workspace per CUDA stream; capturing on fresh streams left 360 MiB per round. Now one capture stream.
  - **Reasoning parser.** Qwen3-2507 Instruct does not think, so `--reasoning-parser auto` reads the chat template.
  - **Metrics.** Histogram sums are rendered at full precision.

- 2026-12-30, sub-step 2: **correctness criterion changed, approved by the user** ("SOTA ise
  yap").
  - The first criterion was fixed before measuring: KL(ref || ours) <= KL(ref || bf16) / 4. It failed on 2 of 3 prompts.
  - The failure is not a bug. Dynamic FP8 amplifies 1-bit differences: one bf16 step of summation-order difference in layer 0 (1 of 12,288 outputs) flips a 128-group's scale later on (1 differing input element gave 360 differing outputs in layer 3).
  - Two *correct* references, fp32 vs fp64 summation, differ by as much as ours does (26 tokens: KL 2.6e-2).
  - New gate: a deterministic per-layer lockstep test. Every FP8 layer's real input in the real model is checked against the reference math on the checkpoint's unfused tensors, within the kernel bound.
  - New end-to-end check: pooled KL(ref64 || ours) <= 2 x KL(ref64 || ref32). Top-1 agreement is reported, not gated.
  - Measured: 224/224 layer calls within the bound; pooled ratio 0.97.
  - This matches how vLLM and SGLang test quantized kernels (against reference math, per layer), with quality measured separately (sub-step 6).
- 2026-12-30, sub-step 2: HF transformers' own FP8 path needs `accelerate` (not a dependency). The reference is HF's bf16 Qwen3 with plain-PyTorch FP8 linears (`tests/fp8_reference.py`).
- 2026-12-30, sub-step 1:
  - Qwen's FP8 recipe was identified as bf16 arithmetic (`scale = bf16(amax/448)`, `q = E4M3(bf16(w/scale))`). It reproduces the official file bit for bit.
  - Scales are stored as bf16 in the checkpoint.
  - `torch`'s `tensor / python_number` on the GPU multiplies by the reciprocal, so it is not correctly rounded. The references divide by a tensor.

- 2026-12-30: plan approved as drafted, with the user's condition that all downloads stay in
  `models/`. The user asked why the 4B models are needed: the answer (the approved roadmap target,
  and the bf16 copy as NVFP4 source and quality reference) and the alternatives (4B-FP8 only, or
  1.7B only) were presented; the user chose the full plan.
- 2026-12-30: plan drafted.
  - Kernel probe results: section 3.2.
  - A local JIT build of `gemm_sm120` ran the machine out of memory.
  - The prebuilt kernel cache was approved by the user and installed.
- 2026-12-30, sub-step 5 (NVFP4), first part:
  - **Static activation scales** (ModelOpt's recipe). Measured per Qwen3-4B decode step, CUDA graph: GEMMs alone 6.54 ms, static quantize + GEMM 6.74 ms, dynamic amax per call 8.14 ms (+21%).
  - **No official NVFP4 checkpoint for our models**, so our own quantizer (`qengine/quant/nvfp4_export.py`, `scripts/quantize_nvfp4.py`) writes NVIDIA ModelOpt's format.
    - Calibration: HF bf16 on the CPU, 32 x 512 WikiText-2 *train* tokens; evaluation uses the *test* split.
    - Fused q/k/v and gate/up share weight_scale_2 and input_scale.
    - Results: 1.7B 2.04 GB, 4B 2.82 GB.
  - **The phase 3 test "alone == together" was replaced** (user approved, 2026-12-30).
    - Measured: mm_fp4 rows are bit-identical for M = 1..2048.
    - The engine differences start as 1-ulp noise in attention (1 vs many queries) and grow 15-20x through the NVFP4 layers: one block max re-rounds 16 codes.
    - Path noise: one-shot vs token-by-token, teacher forced, 300 WikiText tokens. bf16 KL 1.4e-3; 1.7B NVFP4 KL 0.216.
    - New tests: `test_nvfp4_linear_rows_do_not_depend_on_the_batch` (exact), and `test_nvfp4_engine_adds_no_more_noise_than_the_model_has_between_two_exact_orders` (KL(one-shot || engine) <= 2 x KL(one-shot || token-by-token)).
  - **Quality of plain RTN NVFP4** (300 WikiText test tokens, teacher forced, vs bf16):

    | Model | KL | top-1 |
    |---|---|---|
    | 1.7B NVFP4 | 0.331 | 0.777 |
    | 4B NVFP4 | 0.158 | 0.893 |
    | 4B FP8 (reference) | 0.012 | 0.943 |

    - The exporter is not at fault: weight relative error 9.4-9.5%, the same as RTN on Gaussian data.
    - Weights alone (W4A16) already give KL 0.18 on 1.7B.
    - Layer 2's down_proj (calibrated amax 16,320) has 94.7% subnormal activation block scales, but restoring it to bf16 only lowers the KL from 0.331 to 0.305.
    - Next, chosen by the user: a cheap per-block weight scale search (B), before GPTQ or rotations.
- 2026-12-30, sub-step 5, scale search (user's choice B, cheap step first):
  - `nvfp4.quantize_scale_search`: each 16-value weight block tries 17 scale multipliers (0.70 .. 1.10 x the RTN scale) and keeps the smallest squared error; "act" weights the error by the calibration mean of input^2 per column.
  - Results on 4 x 512 WikiText-2 test tokens vs bf16, teacher forced:

    | Model | KL | top-1 | PPL |
    |---|---|---|---|
    | 1.7B bf16 | - | - | 21.08 |
    | 1.7B RTN | 0.262 | 0.796 | 25.36 |
    | 1.7B mse | 0.248 | 0.798 | 25.47 |
    | **1.7B act** | **0.192** | **0.817** | **23.27** |
    | 4B bf16 (HF, CPU) | - | - | 13.15 |
    | 4B FP8 | 0.0074 | 0.959 | 13.22 |
    | 4B RTN | 0.113 | 0.868 | 14.62 |
    | **4B act** | **0.097** | **0.876** | **14.07** |

  - "act" is the default (`scripts/quantize_nvfp4.py --scale-search act`); `models/*-NVFP4` are act and `models/*-NVFP4-rtn` are kept for sub-step 6's table.
  - No run-time cost: same format, same kernel.
