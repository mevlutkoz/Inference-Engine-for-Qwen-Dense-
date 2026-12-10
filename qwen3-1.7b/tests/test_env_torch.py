"""Phase 0 smoke tests: does PyTorch really run on this GPU (RTX 5070 Laptop, sm_120)?"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_cuda_device_is_sm120():
    # (12, 0) = consumer Blackwell. If torch was built without sm_120 kernels,
    # this still reports (12, 0), so the matmul test below is the real proof.
    assert torch.cuda.get_device_capability(0) == (12, 0)


def test_torch_cuda_version_supported_by_driver():
    # The driver (595.x) supports CUDA runtimes up to 13.2. A wheel built for a
    # newer runtime would fail at the first kernel launch.
    major, minor = (int(x) for x in torch.version.cuda.split(".")[:2])
    assert (major, minor) <= (13, 2), f"torch built for CUDA {torch.version.cuda}"


@pytest.mark.parametrize("dtype, atol, rtol", [
    (torch.float32, 1e-3, 1e-3),
    # bf16 keeps only ~3 significant decimal digits, so the tolerance is looser.
    # The reference is computed in fp32 on the CPU from the same bf16 inputs.
    (torch.bfloat16, 1e-1, 2e-2),
])
def test_matmul_matches_cpu(dtype, atol, rtol):
    torch.manual_seed(0)
    a = torch.randn(512, 1024, dtype=dtype)
    b = torch.randn(1024, 256, dtype=dtype)

    expected = a.float() @ b.float()                 # CPU, fp32 reference
    got = (a.cuda() @ b.cuda()).float().cpu()        # GPU, runs a real sm_120 kernel

    torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
