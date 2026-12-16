"""Our own Triton kernels (phase 2+)."""

import os

# FMA contraction OFF (Triton 3.9 still defaults to ON and warns that 3.10 will flip it).
# With it on, the compiler turned HF's  bf16(a*cos) + bf16(b*sin)  into one fma.rn.bf16x2 that
# skips the rounding of the product, and fused the squares of RMSNorm's sum into FMAs: ~9% of
# QK-Norm+RoPE outputs then differed from eager torch by 1 bf16 step (measured, sub-step 5b).
# Eager torch never fuses across separate ops, so to mirror it every launch also passes
# enable_fp_fusion=False explicitly; this default only covers anything we forget.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")
