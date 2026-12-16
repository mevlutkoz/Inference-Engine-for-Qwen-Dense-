"""Rotary position embedding (RoPE), NeoX "half-rotation" layout as used by Qwen3.

Idea: split each head vector into 64 pairs of numbers; treat each pair as a 2-D point and
rotate it by angle  position * inv_freq[i].  Pair i uses its own speed inv_freq[i]: fast for
the first pairs, very slow for the last ones. Because a rotation by a and one by b differ by
a rotation of (a - b), the dot product q_m . k_n depends only on the distance m - n.

Pairing (NeoX layout): dimension j is paired with dimension j + head_dim/2, NOT with j + 1.
    x = [x0 x1 ... x63 | x64 x65 ... x127]
    pairs: (x0, x64), (x1, x65), ..., (x63, x127)
The other common layout (GPT-J / original paper) pairs (x0, x1), (x2, x3)...; using it with
Qwen3 weights gives wrong but plausible-looking output.
"""

from __future__ import annotations

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float):
        super().__init__()
        # Computed on the CPU in fp32, exactly like HF does at init. pow() on CPU and on GPU can
        # differ in the last bit, and that bit would carry into every cos/sin value.
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        # persistent=False: not part of the checkpoint, recomputed from config (the loader
        # refuses persistent buffers).
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.cos_table: torch.Tensor | None = None
        self.sin_table: torch.Tensor | None = None

    @torch.no_grad()
    def precompute(self, max_len: int, dtype: torch.dtype) -> None:
        """Build cos/sin for positions 0..max_len-1 once (phase 2: no per-step trig, no
        per-step allocations). Same elementwise ops as forward(), so every row is bit-identical
        to computing that position on the fly."""
        if (self.cos_table is not None and self.cos_table.shape[0] >= max_len
                and self.cos_table.dtype == dtype):
            # Already there: keep the SAME tensors. A captured CUDA graph reads the table at
            # the address it had at capture time; rebuilding it would leave the graph reading
            # freed memory (this happened in a test, sub-step 6).
            return
        positions = torch.arange(max_len, device=self.inv_freq.device)
        self.cos_table, self.sin_table = self.forward(positions, dtype)

    def table_slice(self, start: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin rows start..start+length-1 as views (no copy, no kernel)."""
        assert self.cos_table is not None, "call precompute() first"
        return self.cos_table[start : start + length], self.sin_table[start : start + length]

    @torch.no_grad()
    def forward(self, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: int tensor [T] (starting at 0 for the first prompt token).

        Returns cos, sin of shape [T, head_dim] in `dtype`. Angles and cos/sin are computed in
        fp32 (position * inv_freq reaches ~40000 rad; bf16 could not even represent the angle)
        and only the final values are cast to the model dtype, as in HF.
        """
        freqs = positions[:, None].float() * self.inv_freq.to(device=positions.device, dtype=torch.float)
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]: pair (j, j+64) shares angle j
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[a | b] -> [-b | a]. Together with cos/sin this is the 2-D rotation of every (a_j, b_j)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, num_heads, head_dim]; cos, sin: [T, head_dim] (broadcast over heads).

    For one pair (a, b) at angle t this computes (a cos t - b sin t, b cos t + a sin t),
    i.e. a rotation by t. Same op order as HF: (x * cos) + (rotate_half(x) * sin).
    """
    cos = cos.unsqueeze(1)  # [T, 1, head_dim]
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)
