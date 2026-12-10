# Phase 0 plan: environment, measurements and baseline

Status: **draft, waiting for user approval** (2026-12-10)

## 1. What will we do in this phase?

We set up a clean, reproducible Python environment for the engine and prove that every
GPU library we depend on (PyTorch, Triton, FlashInfer) really runs on this RTX 5070 Laptop
(sm_120). Then we measure two numbers that guide the whole project: the **real memory
bandwidth** of the GPU and the **speed of plain Hugging Face `transformers`** on Qwen3-1.7B.

## 2. Why is it needed?

There is nothing yet: no git repository, no venv, no model weights. More importantly, we
have no reference numbers. Without them we cannot say whether a future optimization is
"good". Batch-size-1 decode is memory-bound: every generated token must read all weights
from VRAM once. So `measured bandwidth / bytes read per token` gives a hard speed ceiling.
The HF baseline gives the floor we must beat. Every later phase is judged between these two.

## 3. Environment found on 2026-12-10 (before any installation)

| Item | Found | Note |
|---|---|---|
| GPU | RTX 5070 Laptop, 8151 MiB | Power cap: 46 W in power-saver, 95 W in balanced (max 115 W) |
| Driver | 595.99.02, supports CUDA **13.2** | Any CUDA runtime <= 13.2 is fine |
| System nvcc | CUDA **13.3** at `/usr/local/cuda` | Newer than the driver's 13.2 (see risk below) |
| uv | 0.13.7 | Installed, no action needed |
| Python | system 3.14.4, uv-managed 3.13.18 | 3.12 not present; `uv` downloads it (no sudo) |
| Git | no repository at `inference-engines/` | Must create |
| Folder name | was `qwen3.1-7b/` | Renamed to `qwen3-1.7b/` on 2026-12-10 to match the CLAUDE.md files |
| Power profile | `balanced` (was power-saver) | Recorded with every benchmark |
| RAM / disk | 30 GiB RAM, 823 GB free | Enough |

Current package versions on PyPI (checked 2026-12-10): torch 2.15.0 (built against CUDA
13.2.2), triton 3.9.0, flashinfer-python 0.7.7, transformers 5.27.0.

## 4. Options and SOTA

### 4.1 PyTorch build

| Option | What it is | Pros | Cons |
|---|---|---|---|
| **PyPI default `torch==2.15.0`** | Linux wheel bundled with CUDA 13.2.2 libraries | Matches driver's CUDA 13.2 exactly; simple install | Large download (~3 GB with CUDA libs) |
| `cu132` index (`download.pytorch.org/whl/cu132`) | Same build, explicit index | Explicit CUDA version | Extra index config in uv |
| `cu128` / `cu130` index | Older CUDA runtimes | Widest library compatibility | No 2.15.0 cp312 wheel found there today |
| Build from source | Compile PyTorch ourselves | Full control | Hours of compile time, no learning value here |

**SOTA / current:** torch 2.15 with CUDA 13.x has native sm_120 support.

### 4.2 Attention kernel library (FlashInfer) on sm_120

| Option | What it is | Pros | Cons |
|---|---|---|---|
| **FlashInfer (JIT)** | Kernels compiled with `nvcc` on first use, cached on disk | Supports sm_120; used by vLLM and SGLang | Needs `nvcc`; first call is slow (compile) |
| FlashInfer + `flashinfer-cubin` | Prebuilt kernels | No compile | Latest cubin package is 0.6.13, does not match 0.7.7 |
| FlashAttention-2 | Classic FA library | Well known | Weak paged-KV/decode API; build issues on sm_120 |
| FA-3 / FA-4 | Hopper / sm_100 only | | **Do not run on this GPU** |
| PyTorch SDPA | Built-in attention | Zero install | No paged KV cache; not enough for phase 3 |

### 4.3 Where `nvcc` comes from (needed by FlashInfer JIT)

| Option | Pros | Cons |
|---|---|---|
| **pip `nvidia-cuda-nvcc==13.2.*` inside the venv** | Matches torch's CUDA 13.2 and the driver; venv-local; no sudo | One more dependency |
| System nvcc 13.3 (`/usr/local/cuda`) | Already installed | Newer than the driver (13.2): code JIT-compiled from PTX may fail to load. Cubins usually still work thanks to CUDA minor-version compatibility, but it is a risk we do not need |
| Upgrade the NVIDIA driver | Removes the mismatch | Needs sudo; out of scope |

### 4.4 Bandwidth measurement method

| Option | What it measures | Note |
|---|---|---|
| `tensor.copy_()` (device to device) | read + write | Count 2x bytes; write traffic makes it differ from decode |
| **Read-only reduction (`tensor.sum()`)** | read only | Closest to decode (weights are only read) |
| **Our own Triton read kernel** | read only | Removes library overhead; first Triton kernel for learning |
| `nvbandwidth` / CUDA samples | copy engines, H2D/D2D | Separate tool, needs a build |

### 4.5 HF baseline configuration

| Option | Note |
|---|---|
| **Default `generate()` (bf16, SDPA, dynamic cache)** | What most users run; **main baseline** |
| Static cache + `torch.compile` | A strong baseline; recorded as a second line if it works on sm_120 |

## 5. Our choices and why

- **PyTorch:** PyPI default `torch==2.15.0` (CUDA 13.2.2). It matches the driver exactly, and we keep the install simple.
- **Python 3.12** via `uv venv --python 3.12`, as required by the shared rules.
- **FlashInfer 0.7.7 in JIT mode**, with **`nvidia-cuda-nvcc==13.2.*` installed into the venv**, so the compiler, the runtime and the driver all agree on CUDA 13.2. The system nvcc 13.3 stays untouched.
- **Bandwidth:** report copy and read-only numbers, and use the **read-only bandwidth as the roofline**, because decode reads weights and writes almost nothing.
- **Baseline:** default HF `generate()`; static cache + `torch.compile` as an optional second line.

## 6. Sub-steps

1. **Repository skeleton.** `git init` at `inference-engines/`,
   add `.gitignore` (`models/`, `.venv/`, `__pycache__/`, caches, `*.nsys-rep`, `*.qdrep`,
   `*.ncu-rep`, FlashInfer JIT cache), add root `README.md`. Create `.venv` with Python 3.12 and a
   minimal `pyproject.toml` (package `qengine`). *Test:* `git status` clean, `.venv/bin/python --version`.
2. **PyTorch + Triton on the GPU.** Install torch and triton. Tests: capability is `(12, 0)`, a bf16
   matmul matches the CPU result, and a tiny Triton vector-add kernel matches PyTorch.
3. **FlashInfer on the GPU.** Install flashinfer-python and the venv nvcc. Test: single-request
   decode attention and a small paged decode call compared with a plain PyTorch
   `softmax(QK^T)V` reference.
4. **Model weights.** Download `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` into `models/` with the `hf`
   CLI from the venv. Record sizes. Verify `git status` does not show them.
5. **Bandwidth and ceiling.** `benchmarks/bandwidth.py`: copy and read-only (torch + Triton)
   for several sizes (256 MB to 2 GB), warmup, >= 5 repetitions, median. Then compute bytes read
   per decode token **from config.json and the actual tensors** and derive the bs=1 ceiling for
   both models, step by step with the user.
6. **HF baseline.** `benchmarks/hf_baseline.py`: chat prompt with the chat template, measure TTFT,
   decode tokens/s (TPOT), `torch.cuda.max_memory_allocated()`; power mode noted; percentage of
   the ceiling reported.
7. **Docs and wrap-up.** `docs/glossary.md` (prefill, decode, memory-bound, compute-bound, roofline,
   TTFT, TPOT, plus new terms), `docs/BENCHMARKS.md`, `requirements.lock`, `docs/phase-0.md`,
   demo command, comprehension questions.

Each sub-step ends with a commit `qwen3-1.7b/phase-0: ...`.

## 7. Success criteria

- `torch.cuda.get_device_capability() == (12, 0)`; torch, Triton and FlashInfer smoke tests pass
  under `uv run pytest`.
- Read-only and copy bandwidth measured (median of >= 5 runs) and recorded.
- Theoretical bs=1 decode ceiling computed for Qwen3-0.6B and Qwen3-1.7B.
- HF baseline (TTFT, decode tok/s, peak memory) for Qwen3-1.7B recorded in `docs/BENCHMARKS.md`
  together with its percentage of the ceiling.
- `requirements.lock` contains exact versions; model weights are not tracked by git.

## 8. Risks

- **Laptop thermals / power:** the GPU power cap depends on the laptop power profile (46 W in power-saver, 95 W enforced in balanced; hardware max 115 W). Numbers can drift; we record
  the power profile and GPU clocks with every benchmark.
- **FlashInfer JIT on sm_120:** if compilation fails after 2-3 attempts, we stop and present options.
- **Expected ceiling (estimate only, to be replaced by measurement):** for Qwen3-1.7B decode reads
  ~3.4 GB per token (28 layers + LM head; the embedding lookup reads one row only), so at ~384 GB/s
  the ceiling would be roughly 110 tokens/s.
