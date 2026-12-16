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

CUDA-graph decode (sub-step 6) reads the SAME memory as a paged cache, without copying:

    k[layer]  [max_len, H, D]  ->  view  [max_len / 16, 16, H, D]   (page p = positions 16p..16p+15)

so FlashInfer's graph-capable BatchDecodeWithPagedKVCacheWrapper can be used. Its page table
is simply pages 0, 1, 2, ... in order. A captured graph has fixed kernel arguments, so the
per-step variable part (sequence length -> number of pages, length of the last page, and the
split-KV work partition FlashInfer computes on the CPU) is written by plan() into fixed GPU
buffers before every replay: 4 tiny async host->device copies per step (measured), the same
scheme vLLM and SGLang use.
"""

from __future__ import annotations

import torch

from qengine.config import Qwen3Config


PAGE_SIZE = 16  # positions per page in the paged VIEW; FlashInfer supports any size, 16 is the
# common choice (vLLM/SGLang). Here it only sets the page-table granularity: no memory waste.
WORKSPACE_BYTES = 128 << 20  # FlashInfer's recommended split-KV scratch buffer


class KVCache:
    def __init__(self, cfg: Qwen3Config, max_len: int, device: str | torch.device, dtype: torch.dtype):
        shape = (cfg.num_hidden_layers, max_len, cfg.num_key_value_heads, cfg.head_dim)
        # zeros, not empty: unwritten rows are never read, but zeros make a bug visible as
        # "attending to nothing" instead of to random garbage.
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.decode_wrapper = None  # built on first plan_decode()
        self.graphs: dict = {}      # captured decode graphs, one per model (engine/cuda_graph.py)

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

    def store_at(self, layer: int, positions: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Like store(), but the positions are a GPU tensor [T]: inside a CUDA graph a Python
        int would be frozen into the captured kernel, so every replay would write the same row.
        No bounds check here (it would need a GPU->CPU sync); the caller checks on the host."""
        self.k[layer].index_copy_(0, positions, k)
        self.v[layer].index_copy_(0, positions, v)

    # ---------------- paged decode (CUDA-graph capable) ----------------

    def _build_decode_wrapper(self) -> None:
        from qengine.model.layers.attention import _fi

        assert self.max_len % PAGE_SIZE == 0, f"max_len must be a multiple of {PAGE_SIZE}"
        dev = self.k.device
        n_pages = self.max_len // PAGE_SIZE
        self._workspace = torch.zeros(WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
        # Fixed GPU buffers the captured kernels read; plan() refills them every step.
        self._indptr = torch.zeros(2, dtype=torch.int32, device=dev)
        self._indices = torch.arange(n_pages, dtype=torch.int32, device=dev)
        self._last_page_len = torch.zeros(1, dtype=torch.int32, device=dev)
        self._indices_host = torch.arange(n_pages, dtype=torch.int32)  # page table: 0, 1, 2, ...
        self.decode_wrapper = _fi().BatchDecodeWithPagedKVCacheWrapper(
            self._workspace, "NHD", use_cuda_graph=True,
            # tensor cores pay off for large query groups; Qwen3-1.7B has 2 query heads per KV
            # head (measured: no gain, sub-step 6).
            use_tensor_cores=False,
            paged_kv_indptr_buffer=self._indptr, paged_kv_indices_buffer=self._indices,
            paged_kv_last_page_len_buffer=self._last_page_len,
        )
        self._paged = [(self.k[i].view(n_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim),
                        self.v[i].view(n_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim))
                       for i in range(self.k.shape[0])]

    def plan_decode(self, seq_len: int, scale: float) -> None:
        """Prepare the next decode step: attention over positions 0 .. seq_len-1 (the new token
        included). CPU work (~50 us) + 4 small async copies; one plan serves all layers."""
        if seq_len > self.max_len:
            raise ValueError(f"KV cache full: need {seq_len} positions, max_len={self.max_len}")
        if self.decode_wrapper is None:
            self._build_decode_wrapper()
        n = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        self.decode_wrapper.plan(
            torch.tensor([0, n], dtype=torch.int32), self._indices_host[:n],
            torch.tensor([seq_len - (n - 1) * PAGE_SIZE], dtype=torch.int32),
            self.num_q_heads, self.num_kv_heads, self.head_dim, PAGE_SIZE,
            q_data_type=self.k.dtype, sm_scale=scale,
        )

    def decode_attention(self, layer: int, q: torch.Tensor) -> torch.Tensor:
        """q: [1, Hq, D] -> [1, Hq, D], over the length given to the last plan_decode()."""
        return self.decode_wrapper.run(q, self._paged[layer])
