"""Attention backends for the KV-cache (engine) path.

"torch":      our own grouped-query matmul + fp32 softmax (cached_attention in qwen3.py);
              readable, works in fp32 (tests), writes the [heads, Tq, Tk] score matrix to VRAM.
"flashinfer": FlashInfer kernels; scores never leave on-chip memory (online softmax), one
              kernel per layer, tuned for GQA decode. bf16/fp16 only.

Both take q [Tq, Hq, D] and the cached k, v [Tk, Hkv, D] (NHD, contiguous) and treat q as the
LAST Tq positions (bottom-right aligned causal mask), so they are interchangeable.
"""

from __future__ import annotations

import warnings

import torch

_flashinfer = None


def _fi():
    """Import FlashInfer lazily: the reference path and fp32 tests must not depend on it."""
    global _flashinfer
    if _flashinfer is None:
        import qengine.cuda_env  # noqa: F401  CUDA_HOME -> venv CUDA 13.2 for FlashInfer's JIT

        # FlashInfer imports nvidia-cutlass-dsl, which warns about its own renamed APIs on import
        # (harmless, see docs/phase-0.md). cutlass installs its own "show" filter when imported,
        # so ours must be added after importing it.
        from cutlass.base_dsl.common import DSLDeprecationWarning

        warnings.filterwarnings("ignore", category=DSLDeprecationWarning)
        import flashinfer

        _flashinfer = flashinfer
    return _flashinfer


def flashinfer_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    fi = _fi()
    if q.shape[0] == 1:
        # Decode: one query token against the whole cache. The decode kernel splits the KV
        # sequence across thread blocks and handles GQA (2 query heads per KV head) itself.
        return fi.single_decode_with_kv_cache(q[0], k, v, kv_layout="NHD", sm_scale=scale)[None]
    # Prefill (or a chunk of it): causal, bottom-right aligned when Tq < Tk.
    return fi.single_prefill_with_kv_cache(q, k, v, causal=True, kv_layout="NHD", sm_scale=scale)
