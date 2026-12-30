"""FP8 block-wise linear layer, the format of Qwen's official FP8 checkpoints (phase 6).

    y = x @ W^T   with   W ~= weight (E4M3, N x K) * weight_scale_inv (fp32, per 128x128 block)

forward():
    1. quantize the bf16 input per token per 128 values (Triton kernel, kernels/fp8_quant.py)
    2. FlashInfer gemm_fp8_nt_groupwise: FP8 tensor-core GEMM that applies both sets of scales
       inside the kernel and writes bf16

Why this kernel (measured in sub-step 1, benchmarks/quant_gemm_bench.py, CUDA graph, M = 1):
the decode GEMMs of Qwen3-4B take 10.77 ms (91% of the bandwidth floor) vs 12.09 ms for
cuBLASLt's per-tensor FP8 and 21.06 ms for bf16. W8A16 (mm_bf16_fp8) has no sm_120 backend.

Parameter names are the checkpoint's (weight, weight_scale_inv), so the strict loader maps
q_proj.weight_scale_inv into qkv_proj.weight_scale_inv like it maps the weights.
"""

from __future__ import annotations

import torch
from torch import nn

from qengine.quant.fp8 import BLOCK, FP8_DTYPE


def _gemm():
    # Imported lazily: flashinfer must come after qengine's CUDA toolkit setup.
    from flashinfer import gemm
    return gemm.gemm_fp8_nt_groupwise


class Fp8Linear(nn.Module):
    """Drop-in for a bias-free nn.Linear(in_features, out_features) with FP8 block weights."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        for name, size in (("in_features", in_features), ("out_features", out_features)):
            if size % BLOCK:
                raise ValueError(f"{name}={size} is not a multiple of the FP8 block size {BLOCK}")
        self.in_features, self.out_features = in_features, out_features
        # requires_grad=False: inference only, and autograd cannot handle float8 parameters.
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=FP8_DTYPE), requires_grad=False)
        # fp32 in memory (what the kernel reads). The checkpoint stores bf16; bf16 -> fp32 is exact.
        self.weight_scale_inv = nn.Parameter(
            torch.empty(out_features // BLOCK, in_features // BLOCK, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from qengine.kernels.fp8_quant import fp8_act_quant

        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features)          # a view for [T, K] inputs
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        xq, xs = fp8_act_quant(x2)
        y = _gemm()(xq, self.weight, xs, self.weight_scale_inv, scale_major_mode="K", out_dtype=x.dtype)
        return y.view(*lead, self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, fp8 block {BLOCK}x{BLOCK}"


def swap_linears_to_fp8(model: nn.Module) -> int:
    """Replace every nn.Linear inside the decoder layers by an Fp8Linear of the same shape.

    Call on the meta device after the model has been cast to its dtype and before to_empty():
    a later model.to(bf16) would turn float8 parameters into bf16. The LM head and the
    embedding are not nn.Linear and stay bf16, as in the official checkpoints (modules_to_not_convert).
    """
    n = 0
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if type(child) is nn.Linear:
                if child.bias is not None:
                    raise ValueError(f"{child_name}: FP8 linear has no bias support (Qwen3 has none)")
                # Built on the child's device (meta): no real memory until to_empty().
                with torch.device(child.weight.device):
                    setattr(parent, child_name, Fp8Linear(child.in_features, child.out_features))
                n += 1
    return n
