# Phase 0: Environment, measurements and baseline

## Summary (3 sentences)

We built a reproducible Python 3.12 environment and proved that PyTorch, Triton and FlashInfer
compute correct results on the RTX 5070 Laptop (sm_120). We measured the real read bandwidth
(370.2 GB/s, 96.4% of the 384 GB/s datasheet) and derived a batch-size-1 decode ceiling of
107.6 tok/s for Qwen3-1.7B. HF transformers reaches 69.3 tok/s by default and 91.9 tok/s
(85.7% of the ceiling) with static cache + torch.compile: that is the bar to beat.

## Problem: what was missing before this phase?

Nothing existed: no git repo, no venv, no weights. More importantly there were no reference
numbers, so no way to judge whether any later optimization is good. bs=1 decode is memory-bound,
so the hardware bandwidth sets a hard ceiling, and an existing implementation (HF) sets the floor.

## Idea: how did we solve it?

Every generated token must read every weight from VRAM once. Like reading a 3.4 GB book cover to
cover before writing each word: the reading speed decides the writing speed.

```
ceiling tok/s = measured read bandwidth / bytes read per token
             = 370.2 GB/s / 3.441 GB = 107.6 tok/s      (Qwen3-1.7B, context 0)

 0 ──────── 69.3 ────────── 91.9 ──── 107.6 tok/s
            HF default      HF compiled   ceiling (roofline)
                            ▲
                    Phase 2 must beat this
```

## Alternatives and SOTA

| Topic | Options | Chosen | Why |
|---|---|---|---|
| PyTorch build | PyPI default (CUDA 13.2), cu128/cu130 index, source build | PyPI `torch==2.15.0` (CUDA 13.2.2) | Matches the driver's max CUDA 13.2 exactly; simple |
| Attention library | FlashInfer, FlashAttention-2, SDPA (FA-3/FA-4 do not run on sm_120) | FlashInfer 0.7.7 (JIT) | sm_120 support, paged KV, used by vLLM/SGLang (SOTA) |
| nvcc for JIT | system 13.3, pip `nvidia-cuda-nvcc` 13.2, driver upgrade | pip 13.2.86 (+ nvvm, crt pinned) | Compiler = runtime = driver version; no sudo |
| Bandwidth method | copy, read-only reduction, own Triton kernel, nvbandwidth | all three in-script; read-only = roofline | Decode only reads weights; copy also writes |
| Baseline | HF default, HF static cache + torch.compile | both | Default = what people run; compiled = strong baseline |

## Decisions we made and why

- **Python 3.12, per-engine `.venv` with uv.** Shared rule; best wheel coverage.
- **CUDA 13.2 everywhere.** torch runtime 13.2.2, venv nvcc 13.2.86, driver max 13.2. The system nvcc
  13.3 is newer than the driver and stays unused.
- **Pin nvcc, nvvm and crt together.** Unpinned, uv resolved nvvm/crt to 13.5 while nvcc stayed 13.2.
- **Symlink overlay as CUDA_HOME** (`qengine/cuda_env.py`), not files inside site-packages.
- **Models pinned to Hugging Face commits** (`scripts/download_models.sh`) for reproducibility.
- **Roofline = best read-only bandwidth**, not copy bandwidth (copy is ~9% lower).
- **No `accelerate`:** load HF models on CPU and `.to("cuda")` instead of `device_map`.

## Code tour: which file does what?

**`qengine/cuda_env.py`**: makes FlashInfer JIT use the venv's CUDA 13.2. Builds
`<venv>/cuda-13.2/` from symlinks because the linker needs `lib64/libcudart.so` and pip ships
only `lib/libcudart.so.13`:

```python
def setup_cuda_env() -> str:
    if "CUDA_HOME" not in os.environ:          # respect a user override
        os.environ["CUDA_HOME"] = str(ensure_overlay())
    return os.environ["CUDA_HOME"]
```

**`tests/test_env_torch.py`**: sm_120 capability, torch CUDA <= driver CUDA, fp32/bf16 matmul vs CPU.

**`tests/test_env_triton.py`**: our first Triton kernel (vector add). The mask protects the last,
partial block:

```python
offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
mask = offsets < n_elements
```

**`tests/reference_attention.py`**: readable fp32 `softmax(QK^T/sqrt(d))V` with GQA
(`repeat_interleave` of KV heads). Ground truth for FlashInfer tests.

**`tests/test_env_flashinfer.py`**: FlashInfer uses venv CUDA 13.2; single decode (kv_len 1..4096)
and batched paged decode with *shuffled* pages match the reference (bf16, atol=rtol=1e-2; measured
max error <= 9.8e-4).

**`scripts/download_models.sh`**, **`tests/test_models_present.py`**: pinned downloads; headers
readable, index consistent, weights ignored by git.

**`benchmarks/common.py`**: CUDA-event timing (`gpu_time_ms`) and `env_snapshot()` (power profile,
power limit, clocks, temperature).

**`benchmarks/bandwidth.py`**: copy / torch sum / Triton read kernel. The read kernel stores one
partial sum per block so the compiler cannot drop the loads.

**`benchmarks/ceiling.py`**: bytes per decode token from safetensors headers + config:
layers + full LM head + one embedding row + context x KV bytes.

**`benchmarks/hf_baseline.py`**: TTFT = time of `generate(1)`, TPOT = (time of `generate(N)` - TTFT)/(N-1),
`min_new_tokens=N` so every run does the same work.

**`scripts/demo_phase0.py`**: environment line, one question, speed vs ceiling.

## How the pieces interact

```
download_models.sh ──► models/*/config.json + *.safetensors
                                 │ (headers only)
bandwidth.py ──► results/bandwidth_balanced.json ──► ceiling.py ──► ceiling tok/s
                                                         │
hf_baseline.py ──► TTFT, TPOT, VRAM ─────────────────────┴──► % of ceiling ──► BENCHMARKS.md

tests/: torch ─► triton ─► (cuda_env ─► flashinfer vs reference_attention) ─► models ─► ceiling
```

## Measurements (before/after table)

There is no "before" yet; these are the reference numbers (details in `BENCHMARKS.md`).

| Measurement | Value |
|---|---|
| Read bandwidth (roofline) | 370.2 GB/s (96.4% of 384) |
| Copy bandwidth | 339.6 GB/s |
| Qwen3-1.7B bytes/token | 3.441 GB |
| Qwen3-1.7B ceiling (ctx 0 / 4096) | 107.6 / 94.7 tok/s |
| HF default decode | 69.3 tok/s (64.6%), TTFT 15.1 ms, peak 3.49 GB |
| HF compiled decode | 91.9 tok/s (85.7%), TTFT 19.1 ms, peak 3.51 GB |
| Test suite | 20 passed |

## Try it yourself

```bash
cd qwen3-1.7b
uv run pytest -v                                              # 20 tests
uv run python scripts/demo_phase0.py --prompt "Türkiye'nin başkenti neresi?"
uv run python scripts/demo_phase0.py --compiled               # static cache + torch.compile
uv run python benchmarks/bandwidth.py                         # ~1 minute
uv run python benchmarks/ceiling.py
uv run python benchmarks/hf_baseline.py --mode default
```

## Open questions / known limitations

- **Phase 2 target (resolved 2026-12-10).** The roadmap said ">= 85% of the ceiling", but HF compiled
  already reaches 85.7%. The user raised the phase 2 target to **>= 90%** (CLAUDE.md updated).
- **Compiled TTFT is higher** (19.1 vs 15.1 ms). Hypothesis (not measured): prefill runs against
  the full-size static cache and is not graph-captured. Check with a profiler in phase 2.
- **Greedy outputs can differ between eager and compiled HF** (seen in the demo on one prompt):
  different bf16 kernel order changes rounding, which can flip a near-tie. Phase 1 correctness
  tests must take this into account.
- **Power profile.** All numbers are in "balanced"; the GPU power limit moved between 78 and 95 W.
  Power-saver mode (46 W) was not measured.
- **Harmless warnings:** FlashInfer imports emit `DSLDeprecationWarning` (cutlass-dsl 4.9 renames);
  Triton 3.9 warns about `TRITON_DEFAULT_FP_FUSION`. We decide on FP fusion in phase 2.
- **First FlashInfer call per kernel variant compiles (~20 s)**; cached in `~/.cache/flashinfer`.
