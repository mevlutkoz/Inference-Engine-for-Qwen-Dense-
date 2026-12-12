"""SwiGLU feed-forward block: down( silu(gate(x)) * up(x) )."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        # nn.Linear stores weight as [out_features, in_features] and computes x @ W.T, the same
        # layout as the checkpoint. bias=False: Qwen3 MLPs have no bias.
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # gate decides "how much" of each of the 6144 channels passes (silu ~ soft on/off),
        # up carries "what" passes; down projects back to the hidden size.
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
