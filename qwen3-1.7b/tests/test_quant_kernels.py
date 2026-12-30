"""Phase 6, sub-step 1: FlashInfer's FP8 / NVFP4 GEMM kernels vs the reference math, on this GPU.

Tolerance (fixed before measuring; success criterion 3 of the phase-6 plan): per output element

    |y - ref| <= 2^-8 * |ref|  +  2 * K * 2^-24 * (|A| @ |B|^T)

- 2^-8 * |ref|: the kernel rounds its fp32 result to bf16 once (bf16 has 8 significant bits).
- K * 2^-24 * (|A| @ |B|^T): the classic worst-case bound for summing K products in fp32
  (each addition can lose half an fp32 ulp); x2 for the per-block scale multiplications.
`ref` is fp32 math on the *same* quantized operands, so quantization error is not part of the
check: only the kernel's own arithmetic is.

The kernels come prebuilt (flashinfer-jit-cache-sm120f); nothing is compiled by these tests.
"""

from pathlib import Path

import pytest
import torch

import qengine  # noqa: F401  (sets up the CUDA toolkit before flashinfer is imported)
from qengine.config import Qwen3Config
from qengine.quant import fp8, nvfp4
from qengine.quant.shapes import linear_shapes

flashinfer = pytest.importorskip("flashinfer")
from flashinfer import gemm as fi_gemm  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")

ENGINE_DIR = Path(__file__).resolve().parents[1]
# Shapes come from config.json; the FP8 checkpoint folder has the same architecture config.
MODELS = {"Qwen3-1.7B": ["Qwen3-1.7B", "Qwen3-1.7B-FP8"],
          "Qwen3-4B": ["Qwen3-4B-Instruct-2507", "Qwen3-4B-Instruct-2507-FP8"]}
M_VALUES = [1, 7, 64, 300]          # decode, an odd small batch, a mid batch, a prefill chunk


@pytest.fixture(scope="module", autouse=True)
def _free_gpu_after_module():
    """Give the cached GPU memory back when this module ends: the 4B-shape tensors leave ~6 GiB
    in PyTorch's caching allocator, and later tests start an engine in ANOTHER process (the
    server tests), which cannot use memory this pytest process still holds."""
    yield
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def _shapes():
    out = []
    for model, folders in MODELS.items():
        found = [ENGINE_DIR / "models" / f / "config.json" for f in folders]
        found = [f for f in found if f.exists()]
        if not found:
            continue
        cfg_file = found[0]
        for name, (n, k) in linear_shapes(Qwen3Config.from_model_dir(cfg_file.parent)).items():
            out.append(pytest.param(n, k, id=f"{model}-{name}-{n}x{k}"))
    return out


def _within_bound(y: torch.Tensor, ref: torch.Tensor, abs_dot: torch.Tensor, k: int) -> None:
    bound = 2.0**-8 * ref.abs() + 2 * k * 2.0**-24 * abs_dot
    excess = (y.float() - ref).abs() - bound
    worst = excess.max().item()
    assert worst <= 0, f"kernel error exceeds the bound by {worst:.3e} (max |ref| {ref.abs().max():.3e})"


def _activations(m: int, k: int) -> torch.Tensor:
    """Gaussian activations with a few outlier channels, like real hidden states."""
    g = torch.Generator(device="cuda").manual_seed(m * 7919 + k)
    x = torch.randn(m, k, device="cuda", generator=g)
    x[:, :: max(k // 8, 1)] *= 20.0
    return x.to(torch.bfloat16)


def _weights(n: int, k: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(n * 31 + k)
    return (torch.randn(n, k, device="cuda", generator=g) * 0.02).to(torch.bfloat16)


# --------------------------------------------------------------------------- FP8 block-wise

@pytest.mark.parametrize("n,k", _shapes())
@pytest.mark.parametrize("m", M_VALUES)
def test_fp8_groupwise_gemm_matches_reference(m, n, k):
    wq, ws = fp8.quantize_weight(_weights(n, k))
    xq, xs = fp8.quantize_act(_activations(m, k))
    # scale_major_mode="K": scales laid out like the checkpoint, (M, K/128) and (N/128, K/128).
    y = fi_gemm.gemm_fp8_nt_groupwise(xq, wq, xs, ws, scale_major_mode="K", out_dtype=torch.bfloat16)
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    a, b = fp8.dequantize_act(xq, xs), fp8.dequantize_weight(wq, ws)
    _within_bound(y, a @ b.T, a.abs() @ b.abs().T, k)


# --------------------------------------------------------------------------- NVFP4

def _nvfp4_operands(m: int, n: int, k: int):
    x, w = _activations(m, k), _weights(n, k)
    g_a = nvfp4.global_scale(x.float().abs().max())
    g_w = nvfp4.global_scale(w.float().abs().max())
    # Activations: FlashInfer's runtime quantizer (what the engine will use), in both layouts.
    a4, a_sf_sw = flashinfer.nvfp4_quantize(x, g_a, sfLayout=flashinfer.SfLayout.layout_128x4)
    a4_lin, a_sf_lin = flashinfer.nvfp4_quantize(x, g_a, sfLayout=flashinfer.SfLayout.layout_linear)
    assert torch.equal(a4, a4_lin)            # the layout only changes where scales go
    # Weights: our own offline quantizer + our own swizzle.
    b4, b_sf = nvfp4.quantize(w, g_w)
    return x, w, g_a, g_w, a4, a_sf_sw, a_sf_lin.reshape(m, k // 16), b4, b_sf


@pytest.mark.parametrize("n,k", _shapes())
@pytest.mark.parametrize("m", M_VALUES)
def test_nvfp4_gemm_matches_reference(m, n, k):
    _, _, g_a, g_w, a4, a_sf_sw, a_sf_lin, b4, b_sf = _nvfp4_operands(m, n, k)
    alpha = (1.0 / (g_a * g_w)).float().reshape(1)
    y = flashinfer.mm_fp4(a4, b4.T, a_sf_sw, nvfp4.swizzle_128x4(b_sf).T, alpha,
                          torch.bfloat16, backend="cutlass")
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    a = nvfp4.dequantize(a4, a_sf_lin, g_a)
    b = nvfp4.dequantize(b4, b_sf, g_w)
    _within_bound(y, a @ b.T, a.abs() @ b.abs().T, k)


def test_our_nvfp4_quantizer_agrees_with_flashinfer():
    """Ours: exact fp32 math. FlashInfer's default: approximate reciprocals (~1-2 fp32 ulp).
    Only values within a couple of ulp of a rounding boundary can come out differently, so
    (stated before measuring) at most 1 in 10,000 codes and block scales may differ."""
    m, k = 512, 4096
    x = _activations(m, k)
    g = nvfp4.global_scale(x.float().abs().max())
    fi_q, fi_sf = flashinfer.nvfp4_quantize(x, g, sfLayout=flashinfer.SfLayout.layout_linear)
    q, sf = nvfp4.quantize(x, g)
    fi_sf = fi_sf.reshape(m, k // 16)
    codes = lambda p: torch.stack([p & 0xF, p >> 4], dim=-1)   # noqa: E731
    code_diff = (codes(q) != codes(fi_q)).float().mean().item()
    sf_diff = (sf != fi_sf).float().mean().item()
    print(f"differing codes {code_diff:.2e}, differing block scales {sf_diff:.2e}")
    assert code_diff <= 1e-4 and sf_diff <= 1e-4
