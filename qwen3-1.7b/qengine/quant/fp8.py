"""FP8 block-wise quantization: the format of Qwen's official FP8 checkpoints (reference math).

The format (DeepSeek-V3's recipe, `quantization_config.weight_block_size = [128, 128]`):

    weight  W (N x K)  ->  Wq (N x K, float8_e4m3fn)  +  weight_scale_inv (N/128 x K/128, fp32)
                           W[n, k] ~= Wq[n, k] * weight_scale_inv[n // 128, k // 128]

    activation x (M x K) -> xq (M x K, float8_e4m3fn) +  x_scale (M x K/128, fp32)
                           x[m, k] ~= xq[m, k] * x_scale[m, k // 128]       ("dynamic": per call)

Why blocks: one scale per whole tensor lets a single large value (an "outlier") stretch the
scale, so every small value loses precision. With one scale per 128x128 weight tile and per
128 activation values of one token, an outlier only hurts its own block.

Why E4M3 (4 exponent bits, 3 mantissa bits, max 448) and not E5M2 (max 57344): weights and
activations need precision more than range once the block scale has taken care of the range.

This file is the *reference*: plain PyTorch, exact fp32 math, used by tests and by the
offline weight quantizer. The fast GEMM path lives in qengine/quant/linear.py (sub-step 2).
"""

import torch

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0        # largest finite E4M3 value
BLOCK = 128            # Qwen's weight_block_size = [128, 128]; activation group = 128 too
_EPS = 1e-12           # an all-zero block gets a tiny scale instead of a division by zero


def _div(a: torch.Tensor, b: float) -> torch.Tensor:
    """a / b, correctly rounded. On the GPU torch computes `tensor / python_number` as
    tensor * (1 / number), which is not the IEEE division (measured: only 45% of results equal
    the correctly rounded quotient for b = 448). Dividing by a tensor of b's is exact IEEE
    division, the same as the kernels' div_rn."""
    return a / torch.full_like(a, b)


def _check_divisible(name: str, size: int, block: int = BLOCK) -> None:
    # The block-scaled GEMM tiles K and N by 128; a ragged last block would need padding
    # everywhere. All Qwen3 dense shapes are multiples of 128, so we refuse other shapes
    # instead of silently padding.
    if size % block:
        raise ValueError(f"{name}={size} is not a multiple of the FP8 block size {block}")


def quantize_weight(w: torch.Tensor, compute_dtype: torch.dtype = torch.float32
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """W (N x K, any float dtype) -> (Wq float8_e4m3fn N x K, weight_scale_inv fp32 N/128 x K/128).

    scale_inv = amax(block) / 448, so the block's largest value maps exactly to +-448.

    compute_dtype=float32 (default): the division is done in fp32 and rounded once, to E4M3.
    compute_dtype=bfloat16: Qwen's own recipe, measured 2026-12-30 to reproduce the official
    Qwen3-1.7B-FP8 file bit for bit (every byte, every scale): scale = bf16(amax / 448) and
    Wq = E4M3(bf16(W / scale)). The extra bf16 rounding changes ~3% of the bytes by one E4M3
    step; the fp32 version is very slightly closer to the bf16 weights (mean error 0.4% lower).
    """
    n, k = w.shape
    _check_divisible("N", n)
    _check_divisible("K", k)
    blocks = w.to(compute_dtype).reshape(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    scale_inv = _div(blocks.abs().amax(dim=(1, 3)).float().clamp(min=_EPS), FP8_MAX).to(compute_dtype)
    # The cast to E4M3 rounds to nearest even and is exact for values already on its grid.
    wq = (blocks / scale_inv[:, None, :, None]).to(FP8_DTYPE).reshape(n, k)
    return wq, scale_inv.float()


def dequantize_weight(wq: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Inverse of quantize_weight, in fp32."""
    n, k = wq.shape
    blocks = wq.float().reshape(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    return (blocks * scale_inv[:, None, :, None].float()).reshape(n, k)


def quantize_act(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (M x K) -> (xq float8_e4m3fn M x K, x_scale fp32 M x K/128): one scale per token per 128."""
    m, k = x.shape
    _check_divisible("K", k)
    groups = x.float().reshape(m, k // BLOCK, BLOCK)
    scale = _div(groups.abs().amax(dim=2).clamp(min=_EPS), FP8_MAX)
    xq = (groups / scale[:, :, None]).to(FP8_DTYPE).reshape(m, k)
    return xq, scale


def dequantize_act(xq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    m, k = xq.shape
    return (xq.float().reshape(m, k // BLOCK, BLOCK) * scale[:, :, None].float()).reshape(m, k)


def reference_gemm(xq: torch.Tensor, x_scale: torch.Tensor,
                   wq: torch.Tensor, w_scale_inv: torch.Tensor) -> torch.Tensor:
    """y = dequant(x) @ dequant(W)^T in fp32: the exact result a block-scaled FP8 GEMM must give
    before it rounds its output to bf16."""
    return dequantize_act(xq, x_scale) @ dequantize_weight(wq, w_scale_inv).T
