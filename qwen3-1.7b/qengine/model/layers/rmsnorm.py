"""RMSNorm: rescale a vector so its root-mean-square is 1, then apply a learned per-channel gain."""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim))
        self.eps = eps  # from config.json (rms_norm_eps), never hardcoded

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
