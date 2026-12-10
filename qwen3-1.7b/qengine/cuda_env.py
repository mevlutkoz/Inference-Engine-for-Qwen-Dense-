"""Point JIT compilers (FlashInfer) at the CUDA 13.2 toolkit that lives inside our venv.

Why this file exists:
- FlashInfer compiles its kernels on first use (JIT) with `nvcc`.
- It finds nvcc via $CUDA_HOME, else via `which nvcc`. On this machine `which nvcc` finds
  the system toolkit /usr/local/cuda = CUDA 13.3, which is NEWER than what the driver
  supports (13.2). Code built by a newer toolkit may refuse to load on an older driver.
- The pip packages nvidia-cuda-nvcc / nvidia-nvvm / nvidia-cuda-crt (pinned to 13.2.86)
  install a CUDA 13.2 compiler under site-packages/nvidia/cu13. Torch's CUDA runtime is
  also 13.2, so compiler, runtime and driver all agree.

Why an "overlay" directory:
- pip's CUDA layout is made for *running* code, not for *linking* it. FlashInfer links with
  `-L$CUDA_HOME/lib64 -lcudart`, which needs a file literally named `libcudart.so` in a
  folder named `lib64`. pip ships only `lib/libcudart.so.13`.
- So we build `<venv>/cuda-13.2/`, made only of symlinks, that looks like a classic CUDA
  install. We never write into pip-managed site-packages, and the overlay is rebuilt
  automatically if the venv is recreated.
- `-lcuda` (the driver API) is found in /usr/lib/x86_64-linux-gnu, installed by the driver.

Import this module BEFORE importing flashinfer. If the user already set CUDA_HOME,
we respect it (setdefault), so it stays easy to experiment with another toolkit.
"""

import importlib.util
import os
import sys
from pathlib import Path

# Top-level folders of the pip toolkit that the overlay exposes as-is.
_PASSTHROUGH = ("bin", "include", "nvvm")


def pip_cuda_dir() -> Path:
    """Directory of the pip-installed CUDA toolkit (site-packages/nvidia/cu13)."""
    spec = importlib.util.find_spec("nvidia.cu13")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("nvidia.cu13 not found: install nvidia-cuda-nvcc==13.2.* into the venv")
    home = Path(next(iter(spec.submodule_search_locations)))
    if not (home / "bin" / "nvcc").exists():
        raise RuntimeError(f"{home}/bin/nvcc missing: install nvidia-cuda-nvcc==13.2.*")
    return home


def _symlink(link: Path, target: Path) -> None:
    """Create/refresh `link -> target` (idempotent, safe to call on every import)."""
    if link.is_symlink() and link.resolve() == target.resolve():
        return
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target)


def ensure_overlay() -> Path:
    """Build <venv>/cuda-13.2 (symlinks only) and return its path."""
    src = pip_cuda_dir()
    overlay = Path(sys.prefix) / "cuda-13.2"   # sys.prefix = the active venv
    (overlay / "lib64").mkdir(parents=True, exist_ok=True)
    for name in _PASSTHROUGH:
        _symlink(overlay / name, src / name)
    # The one file the linker needs: the unversioned name of the CUDA runtime library.
    _symlink(overlay / "lib64" / "libcudart.so", src / "lib" / "libcudart.so.13")
    return overlay


def setup_cuda_env() -> str:
    """Set CUDA_HOME (if unset) and return the value that will be used."""
    if "CUDA_HOME" not in os.environ:
        os.environ["CUDA_HOME"] = str(ensure_overlay())
    return os.environ["CUDA_HOME"]


setup_cuda_env()
