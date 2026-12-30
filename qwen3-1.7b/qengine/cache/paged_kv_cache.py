"""Paged KV cache: block storage on the GPU + per-request block tables (phase 3, sub-step 1).

GPU memory, one tensor each for K and V, allocated once:

    k: [num_layers, num_blocks, BLOCK_SIZE, num_kv_heads, head_dim]
                        │           │
                        │           └─ 16 positions per block
                        └─ block id (the BlockPool hands them out)

    Qwen3-1.7B: one block = 16 positions x 112 KiB = 1.75 MiB over all 28 layers (K and V).

A request owns a list of blocks, its BLOCK TABLE. Position p of the request lives in
block_table[p // 16] at offset p % 16:

    request A, 40 tokens:  block table [7, 3, 12]
        positions  0..15 -> block 7     16..31 -> block 3     32..39 -> block 12 (8 of 16 used)

Seen as one flat array of rows ("slots"), row = block_id * 16 + offset:

    k[layer].view(num_blocks * 16, H, D)      slot of A's position 35 = 12 * 16 + 3 = 195

The slot is where a NEW token's K/V is written (our Triton QK kernel writes to GPU-given rows,
so it takes slots instead of positions); the block table is what attention READS (FlashInfer's
paged kernels take the [num_blocks, 16, H, D] view plus the block ids of each request).

Only the last block of a request can be partly empty: at most 15 wasted positions per request,
instead of max_len - length with the contiguous cache of phase 2.
"""

from __future__ import annotations

import torch

from qengine.cache.block_pool import BlockPool, KVBlock
from qengine.config import Qwen3Config

BLOCK_SIZE = 16  # vLLM's default; FlashInfer's paged kernels take any size (measured: sub-step 1)


def bytes_per_block(cfg: Qwen3Config, dtype: torch.dtype, block_size: int = BLOCK_SIZE) -> int:
    """K and V of block_size positions, all layers."""
    itemsize = torch.empty((), dtype=dtype).element_size()
    return 2 * cfg.num_hidden_layers * block_size * cfg.num_key_value_heads * cfg.head_dim * itemsize


FP8_KV_MAX = 448.0  # largest finite E4M3 value


def to_kv_dtype(x: torch.Tensor, kv_dtype: torch.dtype) -> torch.Tensor:
    """K/V as the cache stores them. E4M3 (phase 6): saturated to +-448 (an out-of-range value
    would become NaN in a plain cast), round to nearest even, scale 1.0. The fused Triton
    QK-Norm+RoPE kernel writes the same bytes (kernels/qk_norm_rope.py)."""
    if kv_dtype == torch.float8_e4m3fn:
        return x.float().clamp(-FP8_KV_MAX, FP8_KV_MAX).to(kv_dtype)
    return x.to(kv_dtype)


class PagedKVCache:
    def __init__(self, cfg: Qwen3Config, num_blocks: int, device: str | torch.device, dtype: torch.dtype,
                 block_size: int = BLOCK_SIZE, kv_dtype: torch.dtype | None = None):
        """dtype: the model's activation dtype (queries, outputs). kv_dtype: what K/V are stored
        as; None = dtype. torch.float8_e4m3fn (phase 6) halves the bytes per token."""
        kv_dtype = kv_dtype or dtype
        if kv_dtype not in (dtype, torch.float8_e4m3fn):
            raise ValueError(f"unsupported KV cache dtype {kv_dtype} (model dtype {dtype})")
        self.dtype, self.kv_dtype = dtype, kv_dtype
        # Scale 1.0: measured in phase 6, Qwen3's post-norm K and V stay below 448 and their E4M3
        # error is already at the format's floor; FlashInfer gets these factors at run().
        self.k_scale = self.v_scale = 1.0
        shape = (cfg.num_hidden_layers, num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim)
        # zeros, not empty: a bug that reads an unwritten slot then attends to zeros, not garbage
        self.k = torch.zeros(shape, device=device, dtype=kv_dtype)
        self.v = torch.zeros(shape, device=device, dtype=kv_dtype)
        self.block_size = block_size
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.pool = BlockPool(num_blocks)

    @property
    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2

    def paged(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """[num_blocks, block_size, H, D] K and V of one layer: what FlashInfer's paged kernels read."""
        return self.k[layer], self.v[layer]

    def slots(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The same memory as [num_blocks * block_size, H, D] rows: written by slot index. A view."""
        n = self.k.shape[1] * self.block_size
        return (self.k[layer].view(n, self.num_kv_heads, self.head_dim),
                self.v[layer].view(n, self.num_kv_heads, self.head_dim))


class SequenceBlocks:
    """The block table of one request, and the slots of its positions."""

    def __init__(self, block_size: int = BLOCK_SIZE):
        self.block_size = block_size
        self.blocks: list[KVBlock] = []

    @property
    def capacity(self) -> int:
        """Positions that fit in the blocks already held."""
        return len(self.blocks) * self.block_size

    def blocks_needed(self, num_tokens: int) -> int:
        """Extra blocks needed to hold positions 0 .. num_tokens-1."""
        total = -(-num_tokens // self.block_size)  # ceil division
        return max(0, total - len(self.blocks))

    def grow(self, pool: BlockPool, num_tokens: int) -> None:
        """Make room for positions 0 .. num_tokens-1. Raises (taking nothing) if the pool is short;
        the scheduler checks blocks_needed() against pool.num_free first."""
        self.blocks += pool.allocate(self.blocks_needed(num_tokens))

    def block_ids(self) -> list[int]:
        return [b.block_id for b in self.blocks]

    def slot_mapping(self, start: int, end: int) -> list[int]:
        """Slots (flat cache rows) of positions start .. end-1."""
        if end > self.capacity:
            raise ValueError(f"positions up to {end} but only {self.capacity} allocated")
        bs = self.block_size
        return [self.blocks[p // bs].block_id * bs + p % bs for p in range(start, end)]

    def free(self, pool: BlockPool) -> None:
        pool.free(self.blocks)
        self.blocks = []


def profile_num_blocks(model, max_batched_tokens: int, gpu_memory_utilization: float = 0.90,
                       reserve_bytes: int = 0) -> dict:
    """How many KV blocks fit, measured instead of guessed (vLLM's "profile run"):

        KV budget = total VRAM x utilization - in use now - peak activations - reserve

    - in use now: everything the process holds on the device after loading the model (weights,
      CUDA context, cuBLAS/FlashInfer workspaces), read from the driver (mem_get_info);
    - peak activations: measured by running one prefill of max_batched_tokens tokens, the
      largest forward the scheduler will ever issue (its token budget). Measured as the growth
      of what PyTorch's allocator RESERVES from the device, not of what tensors use: the
      allocator works in 2 MiB segments and fragments, and reserved memory is what is gone
      (sub-step 5: an allocated-based estimate left < 2 MiB of slack and was exceeded);
    - reserve: room for later allocations, e.g. CUDA graphs (measured by the engine).
    """
    from qengine.cache.kv_cache import KVCache
    from qengine.engine.generate import generate

    dev = next(model.parameters()).device
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    weights = torch.cuda.memory_allocated(dev)  # for the report
    # Profile with a contiguous cache just big enough: it is allocated BEFORE the baseline, so
    # what grows afterwards is the forward pass itself.
    scratch = KVCache(model.cfg, max_batched_tokens + 16, dev, model.model.embed_tokens.weight.dtype)
    torch.cuda.synchronize(dev)
    before = torch.cuda.memory_reserved(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    generate(model, scratch, [1000] * max_batched_tokens, 1, set(), ignore_eos=True)
    torch.cuda.synchronize(dev)
    activations = torch.cuda.max_memory_reserved(dev) - before
    del scratch
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(dev)
    in_use = total - free
    non_torch = in_use - torch.cuda.memory_reserved(dev)
    return kv_budget(model, total, in_use, weights, non_torch, activations, reserve_bytes, gpu_memory_utilization)


def kv_budget(model, total, in_use, weights, non_torch, activations, reserve, utilization,
              kv_dtype: torch.dtype | None = None) -> dict:
    """KV budget = total x utilization - in use now - peak activations - reserve, in blocks.
    kv_dtype: what the cache stores (None = the model dtype; E4M3 halves bytes per block)."""
    budget = int(total * utilization) - in_use - activations - reserve
    per_block = bytes_per_block(model.cfg, kv_dtype or model.model.embed_tokens.weight.dtype)
    return {"total": total, "in_use": in_use, "weights": weights, "activations": activations,
            "non_torch": non_torch, "reserve": reserve, "budget": budget, "bytes_per_block": per_block,
            "num_blocks": max(0, budget // per_block)}


def page_table_arrays(block_tables: list[list[int]], seq_lens: list[int], block_size: int = BLOCK_SIZE):
    """FlashInfer's CSR form of a batch's block tables (int32, on the host; plan() copies them):

        request 0: len 40, blocks [7, 3, 12]     request 1: len 16, blocks [5]
        indptr        = [0, 3, 4]       request i's blocks are indices[indptr[i] : indptr[i+1]]
        indices       = [7, 3, 12, 5]
        last_page_len = [8, 16]         positions used in each request's last block (1..16)
    """
    indptr, indices, last = [0], [], []
    for blocks, n in zip(block_tables, seq_lens):
        used = -(-n // block_size)
        if n < 1 or used > len(blocks):
            raise ValueError(f"sequence of {n} positions with {len(blocks)} blocks")
        indices += blocks[:used]
        indptr.append(len(indices))
        last.append(n - (used - 1) * block_size)
    as_i32 = lambda x: torch.tensor(x, dtype=torch.int32)  # noqa: E731
    return as_i32(indptr), as_i32(indices), as_i32(last)
