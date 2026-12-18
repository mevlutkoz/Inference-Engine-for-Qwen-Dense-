"""Batch-invariant versions of the model's linear modules (phase 3, sub-step 6).

Same parameters, same names, same weight tying: only forward() changes, from cuBLAS (whose
kernel choice and split-K depend on the number of rows) to qengine/kernels/bi_matmul.py.
use_batch_invariant_gemms() switches the modules of a built model by changing their class, so
the weights are not copied and the loader and tie_weights() are untouched.
"""

from __future__ import annotations

import torch
from torch import nn

from qengine.kernels.bi_matmul import bi_matmul
from qengine.model.layers.embedding import LMHead


class BILinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert self.bias is None  # Qwen3 has no linear biases
        return bi_matmul(x, self.weight)


class BILMHead(LMHead):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return bi_matmul(x, self.weight)


def use_batch_invariant_gemms(model: nn.Module) -> int:
    """Switch every nn.Linear and the LM head of `model` to the batch-invariant GEMM; returns
    how many modules were switched."""
    n = 0
    for m in model.modules():
        if type(m) is nn.Linear:
            m.__class__ = BILinear
            n += 1
        elif type(m) is LMHead:
            m.__class__ = BILMHead
            n += 1
    return n
