"""Our own Triton kernels (phase 2+)."""

import os

# Triton 3.9 warns that its default for fusing a*b+c into one FMA instruction will flip in 3.10.
# Pin today's behaviour (fusion on) explicitly, so a Triton upgrade cannot silently change our
# kernels' rounding. Must be set before the first kernel is compiled.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
