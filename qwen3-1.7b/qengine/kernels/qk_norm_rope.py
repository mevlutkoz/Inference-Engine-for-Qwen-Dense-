"""Fused QK-Norm + RoPE, in place on the fused qkv GEMM output (phase 2, sub-step 5b).

Eager torch per layer: q_norm (~8 kernels) + RoPE on q (~6: two muls, slice, neg, cat, add)
and the same for k: ~28 tiny kernels, each reading and writing a whole q or k tensor. Here one
program handles one head of one token: it loads the head's 128 numbers once, normalizes and
rotates them in registers, and writes them back where they came from.

Layout of one qkv row (Qwen3-1.7B: 16 q heads, 8 k heads, 8 v heads, head_dim 128):

    | q0 | q1 | ... | q15 | k0 | ... | k7 | v0 | ... | v7 |
      <-- program (t, 0..15) -->  <- (t, 16..23) ->   untouched (V has no norm, no RoPE)

q and k heads sit next to each other, so "head h" is at offset h * head_dim for both: one
launch covers all 24 heads; only the norm weight differs (q_norm vs k_norm).

Op order mirrors HF exactly (every torch bf16 op = fp32 math + one rounding):
    n   = bf16( w * bf16( x * rsqrt(mean(x^2) + eps) ) )       per head, fp32 statistics
    out = bf16( bf16(n * cos) + bf16(rotate_half(n) * sin) )   rotate_half([a|b]) = [-b|a]
Only the order of the 128-term sum of squares can differ from torch.

FP8 KV cache (phase 6): with an E4M3 cache the K/V copies are clamped to +-448 (E4M3's largest
finite value; without the clamp a larger value would become NaN) and rounded to nearest even:
the same bytes as torch's x.float().clamp(-448, 448).to(torch.float8_e4m3fn)
(qengine.cache.paged_kv_cache.to_kv_dtype). Scale 1.0, measured to be enough in phase 6.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _to_cache(x, KV_FP8: tl.constexpr):
    """The value as stored in the KV cache: unchanged (bf16 cache) or saturated E4M3."""
    # One return: Triton rejects branches returning different types; KV_FP8 is a compile-time
    # constant, so only one of the two versions of this function is ever compiled.
    if KV_FP8:
        x = tl.clamp(x.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    return x


@triton.jit
def _qk_norm_rope_kernel(
    qkv_ptr, qw_ptr, kw_ptr, cos_ptr, sin_ptr,
    kc_ptr, vc_ptr, pos_ptr,  # KV cache slabs of this layer [max_len, Hkv, D] and positions [T]
    stride_tok, stride_cos, n_q_heads, n_kv_heads, eps, inv_dim,
    HEAD_DIM: tl.constexpr,
    WRITE_KV: tl.constexpr,  # also write the new K and V rows into the cache (sub-step 6)
    KV_FP8: tl.constexpr = False,  # the cache is E4M3 (phase 6): saturate and round on store
):
    tok = tl.program_id(0)
    # 0..Hq-1 = q heads, Hq..Hq+Hkv-1 = k heads, then (WRITE_KV only) v heads.
    head = tl.program_id(1)
    HALF: tl.constexpr = HEAD_DIM // 2
    offs = tl.arange(0, HALF)
    base = qkv_ptr + tok * stride_tok + head * HEAD_DIM  # v heads also follow k heads in qkv
    x1 = tl.load(base + offs)
    x2 = tl.load(base + HALF + offs)

    # WRITE_KV is a compile-time constant: without it this branch is not even compiled (the
    # pointers passed in its place are dummies of another type).
    if WRITE_KV and head >= n_q_heads + n_kv_heads:
        # V head: no norm, no RoPE; only copied to its cache row. Fusing this copy (and the K
        # one below) here replaces 2 separate copy kernels per layer.
        pos = tl.load(pos_ptr + tok)
        row = vc_ptr + (pos * n_kv_heads + (head - n_q_heads - n_kv_heads)) * HEAD_DIM
        tl.store(row + offs, _to_cache(x1, KV_FP8))
        tl.store(row + HALF + offs, _to_cache(x2, KV_FP8))
    else:
        # NeoX pairing: element j rotates with element j + 64, so the two halves are separate.
        dt = x1.dtype
        f1, f2 = x1.to(tl.float32), x2.to(tl.float32)

        # RMSNorm over the whole head (both halves). torch's mean() multiplies the sum by a
        # fp32 1/N; a Triton `/` would compile to an approximate division (div.approx.f32).
        var = (tl.sum(f1 * f1, axis=0) + tl.sum(f2 * f2, axis=0)) * inv_dim
        rs = tl.rsqrt(var + eps)
        is_q = head < n_q_heads
        w1 = tl.where(is_q, tl.load(qw_ptr + offs), tl.load(kw_ptr + offs)).to(tl.float32)
        w2 = tl.where(is_q, tl.load(qw_ptr + HALF + offs), tl.load(kw_ptr + HALF + offs)).to(tl.float32)
        n1 = (w1 * (f1 * rs).to(dt).to(tl.float32)).to(dt).to(tl.float32)  # cast, then weight (HF)
        n2 = (w2 * (f2 * rs).to(dt).to(tl.float32)).to(dt).to(tl.float32)

        # RoPE with this token's row of the precomputed table (in the model dtype, as HF).
        c1 = tl.load(cos_ptr + tok * stride_cos + offs).to(tl.float32)
        c2 = tl.load(cos_ptr + tok * stride_cos + HALF + offs).to(tl.float32)
        s1 = tl.load(sin_ptr + tok * stride_cos + offs).to(tl.float32)
        s2 = tl.load(sin_ptr + tok * stride_cos + HALF + offs).to(tl.float32)
        # first half:  x1*cos1 + (-x2)*sin1      second half:  x2*cos2 + x1*sin2
        o1 = ((n1 * c1).to(dt).to(tl.float32) + (-n2 * s1).to(dt).to(tl.float32)).to(dt)
        o2 = ((n2 * c2).to(dt).to(tl.float32) + (n1 * s2).to(dt).to(tl.float32)).to(dt)
        # In place is safe: every program reads and writes only its own 128 numbers.
        tl.store(base + offs, o1)
        tl.store(base + HALF + offs, o2)
        if WRITE_KV:
            if head >= n_q_heads:  # K head: the rotated key also goes to its cache row
                pos = tl.load(pos_ptr + tok)
                row = kc_ptr + (pos * n_kv_heads + (head - n_q_heads)) * HEAD_DIM
                tl.store(row + offs, _to_cache(o1, KV_FP8))
                tl.store(row + HALF + offs, _to_cache(o2, KV_FP8))


def qk_norm_rope_(
    qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, n_q_heads: int, n_kv_heads: int, eps: float,
    k_cache: torch.Tensor | None = None, v_cache: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> None:
    """In place on qkv [T, (Hq + 2*Hkv) * D]: q and k heads normalized and rotated, v untouched.
    cos, sin: [T, D], row t = position of token t.
    With k_cache / v_cache (one layer's [max_len, Hkv, D] slabs) and positions (GPU int64 [T]):
    the rotated K and the V of token t are also written to cache row positions[t]. No bounds
    check on the GPU: the caller checks the length on the host."""
    T = qkv.shape[0]
    D = q_weight.shape[0]
    assert qkv.dim() == 2 and qkv.stride(-1) == 1 and qkv.shape[1] == (n_q_heads + 2 * n_kv_heads) * D
    assert cos.shape == (T, D) and sin.shape == (T, D) and cos.stride() == sin.stride() and cos.stride(-1) == 1
    assert D % 2 == 0 and (D & (D - 1)) == 0, "head_dim must be a power of two (tl.arange)"
    write = k_cache is not None
    if write:
        for c in (k_cache, v_cache):
            assert c.is_contiguous() and c.shape[1:] == (n_kv_heads, D) and c.dtype in (qkv.dtype, torch.float8_e4m3fn)
        assert positions is not None and positions.shape == (T,) and positions.dtype == torch.int64
    _qk_norm_rope_kernel[(T, n_q_heads + n_kv_heads + (n_kv_heads if write else 0))](
        qkv, q_weight, k_weight, cos, sin,
        k_cache if write else qkv, v_cache if write else qkv, positions if write else qkv,
        qkv.stride(0), cos.stride(0), n_q_heads, n_kv_heads, eps, 1.0 / D,
        HEAD_DIM=D, WRITE_KV=write, KV_FP8=write and k_cache.dtype == torch.float8_e4m3fn, num_warps=1,  # 64 elements per half: one warp, 2 per thread
        enable_fp_fusion=False,  # keep every bf16 rounding HF has (see kernels/__init__.py)
    )
