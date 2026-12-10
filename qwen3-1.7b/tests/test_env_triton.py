"""Phase 0 smoke test: can Triton compile and run our own kernel on sm_120?

This is our first Triton kernel. It is deliberately trivial (out = x + y) so that
the only thing being tested is the toolchain: Python -> Triton IR -> PTX -> sm_120 binary.
"""

import pytest
import torch

triton = pytest.importorskip("triton")
import triton.language as tl  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # Each "program" (≈ one CUDA thread block) handles one chunk of BLOCK_SIZE elements.
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # The last chunk may run past the end of the tensor; the mask turns those
    # out-of-range loads/stores into no-ops instead of memory errors.
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    BLOCK_SIZE = 1024
    # Number of programs = ceil(n / BLOCK_SIZE), so every element is covered once.
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


# 98_765 is not a multiple of 1024: it exercises the mask on the last block.
@pytest.mark.parametrize("n", [1024, 98_765])
def test_triton_add_matches_torch(n):
    torch.manual_seed(0)
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    # Addition is exact in fp32 for the same inputs, so we require bit-exact equality.
    torch.testing.assert_close(triton_add(x, y), x + y, atol=0, rtol=0)
