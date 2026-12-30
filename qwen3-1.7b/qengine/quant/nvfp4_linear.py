"""NVFP4 linear layer (W4A4), NVIDIA ModelOpt's checkpoint format (phase 6, sub-step 5).

    y = x @ W^T     W ~= e2m1(weight) * weight_scale (E4M3, per 16 along K) * weight_scale_2

forward():
    1. FlashInfer nvfp4_quantize: bf16 input -> E2M1 codes + one E4M3 scale per 16 values,
       with the STATIC global scale g_in = 1 / input_scale from calibration (a dynamic amax per
       call was measured +21% per 4B decode step; see quant/nvfp4_export.py)
    2. FlashInfer mm_fp4 (CUTLASS, sm_120 FP4 tensor cores): both block scales applied inside
       the kernel, then alpha = input_scale * weight_scale_2 = 1 / (g_in * g_w), bf16 output

Parameter names are the checkpoint's, so the strict loader maps q_proj.weight_scale into rows of
qkv_proj.weight_scale like the weights. The two scalars of a fused projection must be equal in
all of its pieces (one GEMM has one alpha); the loader checks that.

After loading, finalize() reorders weight_scale in place into the 128x4 tiled layout the GEMM
reads (same bytes, other order) and computes alpha and g_in once, into fixed GPU tensors, so a
CUDA graph replays them without any host work.
"""

from __future__ import annotations

import torch
from torch import nn

from qengine.quant import nvfp4

U8 = torch.uint8
FP8 = torch.float8_e4m3fn


class Nvfp4Linear(nn.Module):
    """Drop-in for a bias-free nn.Linear(in_features, out_features) with NVFP4 weights."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        for name, size in (("in_features", in_features), ("out_features", out_features)):
            # 128: the 128x4 scale tiles cover 128 rows; K/16 then is a multiple of 8 >= 4 columns,
            # so the tiled layout needs no padding and keeps the plain layout's size.
            if size % 128:
                raise ValueError(f"{name}={size} is not a multiple of 128 (NVFP4 linear)")
        self.in_features, self.out_features = in_features, out_features
        no_grad = dict(requires_grad=False)
        # Two 4-bit codes per byte along K (low nibble = even column), as in the file.
        self.weight = nn.Parameter(torch.empty(out_features, in_features // 2, dtype=U8), **no_grad)
        self.weight_scale = nn.Parameter(torch.empty(out_features, in_features // nvfp4.BLOCK, dtype=FP8), **no_grad)
        self.weight_scale_2 = nn.Parameter(torch.empty((), dtype=torch.float32), **no_grad)
        self.input_scale = nn.Parameter(torch.empty((), dtype=torch.float32), **no_grad)
        # Derived once by finalize(); non-persistent: not in the checkpoint.
        self.register_buffer("alpha", torch.empty(1, dtype=torch.float32), persistent=False)
        self.register_buffer("g_in", torch.empty(1, dtype=torch.float32), persistent=False)
        self.finalized = False

    @torch.no_grad()
    def finalize(self) -> None:
        """Call once after the weights are loaded (build_model does)."""
        if self.finalized:
            raise RuntimeError("Nvfp4Linear.finalize() called twice: the scales are already swizzled")
        # view(uint8) before swizzling: swizzle_128x4 copies into a uint8 buffer, and an fp8 ->
        # uint8 *cast* would turn the scales into small integers. We move bytes, not values.
        tiled = nvfp4.swizzle_128x4(self.weight_scale.view(U8))
        assert tiled.shape == self.weight_scale.shape   # no padding (see __init__)
        self.weight_scale.copy_(tiled.view(FP8))
        s_in, s_w = self.input_scale.float(), self.weight_scale_2.float()
        self.alpha.copy_((s_in * s_w).reshape(1))
        self.g_in.copy_((1.0 / s_in).reshape(1))   # the quantizer's g = 1 / s exactly (nvfp4_export.g_of)
        self.finalized = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import flashinfer  # lazily: after qengine's CUDA toolkit setup

        if not self.finalized:
            raise RuntimeError("Nvfp4Linear used before finalize()")
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        a4, a_sf = flashinfer.nvfp4_quantize(x2, self.g_in, sfLayout=flashinfer.SfLayout.layout_128x4)
        # .T views: mm_fp4 takes B as (K/2, N) and its scales as (K/16, N), column-major.
        y = flashinfer.mm_fp4(a4, self.weight.T, a_sf, self.weight_scale.view(U8).T, self.alpha,
                              x.dtype, backend="cutlass")
        return y.view(*lead, self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, nvfp4 block {nvfp4.BLOCK}"


def swap_linears_to_nvfp4(model: nn.Module) -> int:
    """Replace every nn.Linear inside the decoder layers by an Nvfp4Linear (on the meta device,
    after the dtype cast, before to_empty(): same rules as swap_linears_to_fp8)."""
    n = 0
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if type(child) is nn.Linear:
                if child.bias is not None:
                    raise ValueError(f"{child_name}: NVFP4 linear has no bias support (Qwen3 has none)")
                with torch.device(child.weight.device):
                    setattr(parent, child_name, Nvfp4Linear(child.in_features, child.out_features))
                n += 1
    return n


def finalize_nvfp4(model: nn.Module) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, Nvfp4Linear):
            m.finalize()
            n += 1
    return n
