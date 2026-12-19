"""The fused temperature softmax + min-p kernel (phase 4, sub-step 7) against an fp64 reference."""

import pytest
import torch

from qengine.kernels.softmax import temperature_softmax

V = 151936


def reference(x, t, min_p):
    p = torch.softmax(x.double() / t.double().unsqueeze(1), dim=-1)
    p = torch.where(p >= min_p.double().unsqueeze(1) * p.amax(-1, keepdim=True), p, 0.0)
    return p / p.sum(-1, keepdim=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_matches_fp64_reference(dtype):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, V, generator=g) * 4
    x[1, :20000] = float("-inf")           # leading blocks fully masked (grammar, min_tokens)
    x[2, ::2] = float("-inf")              # half the vocabulary masked
    x[3, -1] = 60.0                        # max in the last, partial block
    x[4] = 0.5                             # flat
    x[5, 1:] = float("-inf")               # one allowed token
    x = x.to("cuda", dtype)
    t = torch.tensor([0.7, 1.0, 1.5, 0.1, 1.0, 0.6, 2.0, 1.0], device="cuda")
    min_p = torch.tensor([0.0, 0.0, 0.05, 0.0, 0.3, 0.1, 0.2, 0.9], device="cuda")
    got = temperature_softmax(x, t, min_p)
    ref = reference(x, t, min_p)
    assert not got.isnan().any()
    torch.testing.assert_close(got.double(), ref, rtol=1e-5, atol=1e-10)
    # The min-p cut keeps exactly the same tokens. Compared where fp32 can tell: row 3 (T = 0.1,
    # max 60) has probabilities around 1e-260, which are 0 in fp32 (smallest > 0: 1.4e-45).
    representable = (ref == 0) | (ref > 1e-30)
    assert representable.sum() > 7 * V
    assert torch.equal((got > 0)[representable], (ref > 0)[representable])
    assert (got[0] > 0).sum() > 100_000 and 0 < (got[2] > 0).sum() < 70_000  # guard: the cut cuts
    assert got[5, 0] == 1.0
