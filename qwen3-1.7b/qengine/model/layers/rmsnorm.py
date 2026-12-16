"""RMSNorm: rescale a vector so its root-mean-square is 1, then apply a learned per-channel gain."""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, backend: str = "torch"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps  # from config.json (rms_norm_eps), never hardcoded
        self.backend = backend  # "torch" (eager, mirrors HF), "triton" or "flashinfer" (fused)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The exact op order below mirrors HF Qwen3RMSNorm so bf16 results are bit-identical:
        #   1. compute in fp32: squaring bf16 values loses too much precision in the mean,
        #   2. cast the normalized vector back to the input dtype,
        #   3. THEN multiply by the weight, in the model dtype.
        # Multiplying by the weight before the cast would be mathematically equal but round
        # differently in bf16 (a real difference we would see in the logits).
        input_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(input_dtype)

    def add_forward(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Residual add followed by this norm: returns (norm(x + residual), x + residual).

        The decoder layer needs both: the sum is the new residual stream, its norm feeds the
        next block. "triton" does it in one kernel IN PLACE (x and residual are overwritten
        and returned); "torch" is the eager reference, bit-identical to `h = x + r; norm(h)`.
        """
        if self.backend == "triton":
            from qengine.kernels.add_rmsnorm import fused_add_rmsnorm_

            fused_add_rmsnorm_(x, residual, self.weight, self.eps)
            return x, residual
        if self.backend == "flashinfer":
            from qengine.model.layers.attention import _fi

            _fi().norm.fused_add_rmsnorm(x, residual, self.weight, self.eps)
            return x, residual
        h = x + residual
        return self(h), h

    def first_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Norm without residual add, out of place (x stays the residual stream)."""
        if self.backend == "triton":
            from qengine.kernels.add_rmsnorm import rmsnorm

            return rmsnorm(x, self.weight, self.eps)
        if self.backend == "flashinfer":
            from qengine.model.layers.attention import _fi

            return _fi().norm.rmsnorm(x, self.weight, self.eps)
        return self(x)
