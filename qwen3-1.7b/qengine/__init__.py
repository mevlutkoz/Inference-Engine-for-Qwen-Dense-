"""qengine: a from-scratch inference engine for Qwen3 dense models."""

# Before anything can import flashinfer: point its JIT compiler at the venv's CUDA 13.2
# toolkit (qengine/cuda_env.py). FlashInfer caches the toolkit path on first use, and when the
# path changes it silently rebuilds its cached kernels with the new compiler. A module that
# imported flashinfer before this ran made the phase 4 test suite rebuild six JIT modules with
# the system's CUDA 13.3 (newer than the driver supports); doing it at package import makes the
# order impossible to get wrong from inside qengine.
import qengine.cuda_env  # noqa: F401,E402

__version__ = "0.0.1"
