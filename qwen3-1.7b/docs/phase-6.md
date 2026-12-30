# Phase 6: Quantization (FP8, NVFP4, FP8 KV cache)

## Summary (3 sentences)

The engine now runs Qwen's official FP8 checkpoints (block-wise E4M3, FlashInfer groupwise GEMM), our own NVFP4 W4A4 checkpoints (ModelOpt format, written by our quantizer, FlashInfer CUTLASS FP4 GEMM), and an FP8 E4M3 KV cache.

Qwen3-4B-Instruct-2507 is 8 GB in bf16 and does not fit the 8 GB GPU. Quantized, it runs and is served:
- **FP8:** 73.6 tok/s at batch size 1, 87.9% of its ceiling.
- **NVFP4:** 101.4 tok/s.
- **NVFP4 + FP8 KV, 64 concurrent requests:** 2,680 tok/s.

Quality was measured on every format. FP8 is nearly free (4B: PPL +0.5%, GSM8K 94.0%). NVFP4 costs real quality (4B: PPL +6.7%, GSM8K 92.0%), and our activation-weighted scale search recovers part of it.

## Problem: what was missing before this phase?

After phase 5, Qwen3-1.7B decoded at 100.6 tok/s, 93.8% of its 107.6 tok/s ceiling. At batch size 1 every token reads all weights once:
- 3.44 GB per token at 370 GB/s means at most 107 tok/s;
- no kernel can beat that.

The 4B model (8.05 GB in bf16) did not fit at all. The only ways past the ceiling are:
- read fewer bytes per token (quantization, this phase), or
- produce several tokens per read (phase 7).

## Idea: how did we solve it?

Store weights in fewer bits and let the tensor cores multiply the small numbers directly. Small blocks with their own scale keep the error low.

```
bf16 weight row (2 bytes per value)
FP8  block-wise : [ 128 x 128 E4M3 values (1 byte) ] + 1 fp32 scale per block
NVFP4           : [ 16 E2M1 values (half a byte)   ] + 1 E4M3 scale per 16 values + 1 fp32 per tensor

decode step, per linear layer (W4A4 / W8A8):
  x (bf16) -> quantize per token/block -> FP8/FP4 tensor-core GEMM (scales applied inside) -> bf16 y
```

Bytes read per token, Qwen3-4B:
- bf16: 8.05 GB (does not fit);
- FP8: 4.42 GB;
- NVFP4: 2.83 GB.

The LM head stays bf16 in every format.

## Alternatives and SOTA

| Option | Used by | Pros | Cons | Our choice |
|---|---|---|---|---|
| FP8 block-wise W8A8 (official Qwen checkpoints) | Qwen, DeepSeek, vLLM, SGLang | Near-lossless; vendor checkpoint | 1 byte per weight | **yes** |
| FP8 per-tensor (cuBLASLt) | TensorRT-LLM, vLLM | Simple | Measured slower at M = 1 (12.09 vs 10.77 ms); worse quality | no |
| INT4 W4A16 (GPTQ/AWQ + Marlin) | vLLM, llama.cpp | Mature quality | Kernels not in our stack; prefill in bf16 | no |
| **NVFP4 W4A4** | NVIDIA ModelOpt, TensorRT-LLM, vLLM/SGLang on Blackwell (SOTA 4-bit on Blackwell) | Half of FP8's bytes, FP4 tensor cores | Largest quality loss | **yes** (own quantizer) |
| NVFP4 W4A16 | llm-compressor | Less loss | No native sm_120 kernel path | no |
| Activation scale: dynamic per call | some research code | Adapts to every input | Measured +21% per decode step | no |
| Activation scale: **static, calibrated** | ModelOpt, llm-compressor | No run-time cost | An input above calibration saturates | **yes** |
| Weight scales: RTN (block max → 6) | ModelOpt default | Simplest | Not error-optimal | kept as `-rtn` for comparison |
| Weight scales: **activation-weighted search** | AWQ-style importance, ModelOpt/FP-Quant scale search | Recovers part of the loss, free at run time | Longer export (about 1 min) | **yes** |
| GPTQ / Hadamard rotations (MR-GPTQ, QuaRot) | research SOTA for FP4 | Larger quality gains | Much more code; online rotation kernels | not done (open) |
| KV cache: **FP8 E4M3, scale 1.0** | vLLM default | 2× tokens, simple | Small error (2.6-2.9% per value, the format's floor) | **yes** |

## Decisions we made and why

1. **FP8 first, on the official checkpoints.** Measured kernel choice at M = 1: FlashInfer `gemm_fp8_nt_groupwise` reaches 91% of the floor, faster than cuBLASLt per-tensor. W8A16 has no sm_120 backend.
2. **The FP8 correctness criterion was changed, with approval.**
   - FP8's dynamic activation scales amplify 1-bit differences: one changed group max re-scales 128 values.
   - The gate is now a per-layer lockstep check against the checkpoint's own math. End to end, KL(ref64 || ours) must be at most 2 × KL(ref64 || ref32), the distance between two correct references.
3. **One CUDA capture stream per device.** FlashInfer keeps a 40 MiB workspace per stream; capturing graphs on new streams leaked 360 MiB per round.
4. **The reasoning parser follows the chat template.** The 2507 model has no `<think>`.
5. **FP8 KV cache:** scale 1.0 with a saturating cast (clamp to ±448); paged cache only; refused in batch-invariant mode.
6. **NVFP4 with our own quantizer in ModelOpt's format.** No official NVFP4 checkpoint exists for our models, and the format lets the loader read NVIDIA's NVFP4 checkpoints too.
   - Calibration: HF bf16 on the CPU, 32 × 512 WikiText-2 *train* tokens.
   - Fused q/k/v and gate/up share one weight and one input global scale (one GEMM has one alpha).
7. **Static activation scales**, measured: 6.74 ms vs 8.14 ms per 4B decode step for dynamic ones.
8. **The test "alone == together" was replaced for NVFP4, with approval.**
   - Measured: the FP4 GEMM is row-invariant (M = 1..2048).
   - The 1-ulp attention difference between 1 and many queries grows 15-20× through NVFP4 layers.
   - New gates: an exact row-invariance test, and a teacher-forced KL test (engine ≤ 2 × the model's own path noise).
9. **Activation-weighted scale search as the default NVFP4 recipe** (user's choice: cheap step before GPTQ).

## Code tour: which file does what?

- `qengine/quant/fp8.py`, `qengine/quant/nvfp4.py`: reference math in plain PyTorch.
  - Quantize, dequantize, the 128×4 scale swizzle.
  - `quantize_scale_search`: 17 candidate block scales (0.70-1.10 × RTN), smallest (optionally activation-weighted) squared error; RTN is always a candidate, so the search is never worse on its objective.
- `qengine/kernels/fp8_quant.py`: Triton per-token 1×128 activation quantization for FP8.
- `qengine/quant/linear.py`: `Fp8Linear`, the drop-in for `nn.Linear`.
- `qengine/quant/nvfp4_linear.py`: `Nvfp4Linear`.
  - Parameters keep the file layout.
  - `finalize()` reorders the block scales in place into the GEMM's tile layout (a byte view, not a cast) and fixes `alpha` and `g_in` as GPU tensors, so a CUDA graph replays them.
  ```python
  a4, a_sf = flashinfer.nvfp4_quantize(x2, self.g_in, sfLayout=flashinfer.SfLayout.layout_128x4)
  y = flashinfer.mm_fp4(a4, self.weight.T, a_sf, self.weight_scale.view(U8).T, self.alpha, x.dtype, backend="cutlass")
  ```
- `qengine/quant/nvfp4_export.py` + `scripts/quantize_nvfp4.py`: calibration (amax and mean x² per input channel), group quantization, ModelOpt checkpoint writer.
- `qengine/config.py`: accepts exactly Qwen's FP8 config and ModelOpt NVFP4; every variant is refused with a clear error.
- `qengine/model/loader.py`: scalar parameters. All pieces of a fused projection must carry the same value.
- `qengine/model/qwen3.py`: swaps linears to `Fp8Linear` / `Nvfp4Linear` on the meta device; finalizes NVFP4 after loading; maps fused scale rows.
- `qengine/cache/paged_kv_cache.py`, `qengine/kernels/qk_norm_rope.py`: FP8 KV storage, the saturating cast in the fused Triton write, FlashInfer `kv_data_type`.
- `qengine/engine/cuda_graph.py`, `model_runner.py`: one capture stream; FP8 KV plans.
- Benchmarks:
  - `benchmarks/quant_gemm_bench.py`: GEMM per format.
  - `engine_bench.py`: batch size 1.
  - `serving_bench.py`: concurrency, with `--model`, `--kv-cache-dtype`.
  - `quality_eval.py`: WikiText and GSM8K.

## How the pieces interact

```
offline:  bf16 checkpoint --(HF on CPU, WikiText train)--> calibration amax, mean x^2
                         --(GPU, per fused group, scale search)--> ModelOpt NVFP4 safetensors
load:     config.json quantization_config -> quant_method fp8 | nvfp4
          meta model -> swap nn.Linear -> to_empty -> strict loader (fused rows, shared scalars)
          -> Nvfp4Linear.finalize() (swizzle scales, alpha, g_in)
run:      x -> [act quantize] -> FP8/FP4 GEMM -> bf16 -> norms, attention (FlashInfer, bf16 or FP8 KV) ...
          decode steps captured as CUDA graphs on one capture stream
```

## Measurements (before/after)

Full tables are in `docs/BENCHMARKS.md`, 2026-12-30.

**Batch size 1:**

| Model | Before (bf16) | FP8 | NVFP4 |
|---|---|---|---|
| 1.7B decode | 100.5 tok/s (93.7%) | 155.1 (85.5%) | 197.9 (76.2%) |
| 1.7B peak VRAM | 3.81 GiB | 2.58 GiB | 2.01 GiB |
| 4B decode | does not fit | **73.6 (87.9%)** | **101.4 (77.6%)** |

**4B, 64 concurrent requests:**

| Format | Throughput |
|---|---|
| FP8 + bf16 KV | 785 tok/s |
| FP8 + FP8 KV | 1,299 tok/s |
| NVFP4 + bf16 KV | 1,882 tok/s |
| NVFP4 + FP8 KV | 2,680 tok/s |

**Quality:**

| Format | 4B PPL | 4B GSM8K | 1.7B PPL | 1.7B GSM8K |
|---|---|---|---|---|
| bf16 | 14.13 | does not fit | 21.81 | 79.5% |
| FP8 | +0.5% | 94.0% | +1.2% | 80.0% |
| NVFP4 RTN | +8.5% | 91.5% | +20.0% | 69.0% |
| NVFP4 act search | +6.7% | 92.0% | +10.0% | 71.5% |

Success criteria:

| # | Criterion | Result |
|---|---|---|
| 1 | 4B runs in 8 GB, served, ≥ 8k KV | Met. FP8 + FP8 KV: 17,760 tokens, `test_fp8_server`. NVFP4: 18,000 tokens with a bf16 KV cache. FP8 with a bf16 KV cache leaves 7,536 tokens, just under 8k. |
| 2 | 4B FP8 ≥ 80% of ceiling | Met: 87.9%. |
| 3 | Kernels match the reference quantized math | Met. Per-layer lockstep: FP8 224/224, NVFP4 224 + 288 calls inside the bound. |
| 4 | Quality loss measured | Met. Tables above. |
| 5 | 1.7B FP8 and NVFP4 faster than bf16 | Met: 1.54× and 1.97×. |
| 6 | Full suite green | Met: 642 passed. |

## Try it yourself

```bash
uv run python scripts/demo_phase6.py                       # 4B FP8 vs NVFP4: answer, tok/s, memory, KV room
uv run python scripts/demo_phase6.py --kv-cache-dtype fp8
uv run python scripts/serve.py --model models/Qwen3-4B-Instruct-2507-NVFP4 --kv-cache-dtype fp8
uv run python scripts/quantize_nvfp4.py models/Qwen3-1.7B models/Qwen3-1.7B-NVFP4
uv run python benchmarks/quality_eval.py gsm8k --model Qwen3-4B-Instruct-2507-NVFP4
```

## Open questions / known limitations

- **NVFP4 quality.** GPTQ for the NVFP4 grid, or Hadamard rotations (MR-GPTQ, QuaRot), are the next SOTA steps. Expected larger gains, not measured.
- **NVFP4 speed.** It runs at 77% of its ceiling, vs 88% for FP8:
  - the FP4 GEMMs reach about 80% of the floor;
  - activation quantization is a separate kernel per linear; a fused RMSNorm + FP4 quantize was not tried.
- **NVFP4 TTFT:** 19.9 ms vs 14.2 ms for FP8 at a 19-token prompt. FlashInfer's wrapper costs about 38 µs of CPU per eager call.
- **The LM head stays bf16:** 0.78 GB, 28% of the 4B NVFP4 read. Quantizing it was not measured.
- **FP8 KV cache uses scale 1.0.** Calibrated per-layer scales (ModelOpt `kv_cache_quant_algo`) are refused by the config rather than implemented.
- **Not supported with quantized models:**
  - batch-invariant mode;
  - the contiguous (phase 2) KV cache in FP8 (bf16 only).
- **The 4B nsys breakdown was recorded at a low SM clock** (during a download).
