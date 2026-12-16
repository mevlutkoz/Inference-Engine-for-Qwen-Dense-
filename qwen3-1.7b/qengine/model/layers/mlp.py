"""SwiGLU feed-forward block: down( silu(gate(x)) * up(x) )."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, fused: bool = False, act_backend: str = "torch"):
        super().__init__()
        self.fused = fused
        # The fused kernels read the gate_up output, so they need fused weights.
        self.act_backend = act_backend if fused else "torch"
        if fused:
            # gate and up both read x: one [2 x 6144, 2048] GEMM reads x once and launches one
            # kernel. Rows 0..6143 = gate_proj, rows 6144.. = up_proj (filled by the loader).
            self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
            return
        # nn.Linear stores weight as [out_features, in_features] and computes x @ W.T, the same
        # layout as the checkpoint. bias=False: Qwen3 MLPs have no bias.
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_backend == "triton":
            from qengine.kernels.silu_mul import silu_mul

            return self.down_proj(silu_mul(self.gate_up_proj(x)))
        if self.act_backend == "flashinfer":
            from qengine.model.layers.attention import _fi

            return self.down_proj(_fi().activation.silu_and_mul(self.gate_up_proj(x)))
        if self.fused:
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        # gate decides "how much" of each of the 6144 channels passes (silu ~ soft on/off),
        # up carries "what" passes; down projects back to the hidden size.
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
