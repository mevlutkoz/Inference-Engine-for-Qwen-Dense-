"""Contiguous KV cache for one sequence (phase 2; paged blocks come in phase 3).

Memory layout, one big tensor each for K and V:

    k: [num_layers, max_len, num_kv_heads, head_dim]
              │        │
              │        └─ token position: row p holds the key of the token at position p
              └─ one slab per decoder layer

    Qwen3-1.7B: 28 layers x 8 KV heads x 128 dims x 2 bytes = 56 KiB per token for K,
    the same for V -> 112 KiB per token; max_len 4096 -> 448 MiB, allocated once.

k[layer, :n] is a contiguous [n, num_kv_heads, head_dim] block ("NHD" layout), exactly what
FlashInfer's single-sequence kernels read (sub-step 4).
"""

from __future__ import annotations

import torch

from qengine.config import Qwen3Config


class KVCache:
    def __init__(self, cfg: Qwen3Config, max_len: int, device: str | torch.device, dtype: torch.dtype):
        shape = (cfg.num_hidden_layers, max_len, cfg.num_key_value_heads, cfg.head_dim)
        # zeros, not empty: unwritten rows are never read, but zeros make a bug visible as
        # "attending to nothing" instead of to random garbage.
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2

    def store(self, layer: int, start: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write the K/V of tokens at positions start .. start+T-1 (k, v: [T, kv_heads, D])."""
        end = start + k.shape[0]
        if end > self.max_len:
            raise ValueError(f"KV cache full: need {end} positions, max_len={self.max_len}")
        self.k[layer, start:end] = k
        self.v[layer, start:end] = v

    def get(self, layer: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """K/V of positions 0 .. end-1 for one layer: views, no copy."""
        return self.k[layer, :end], self.v[layer, :end]
