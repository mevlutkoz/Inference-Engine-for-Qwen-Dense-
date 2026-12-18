"""Phase 0 smoke tests: does FlashInfer compile (JIT) and compute correct attention on sm_120?

The shapes mimic Qwen3-1.7B (16 query heads, 8 KV heads, head_dim 128) because those are
the kernel variants we will actually use. These numbers are test inputs only; engine code
always reads them from config.json.
"""

import pytest
import torch

import qengine.cuda_env  # noqa: F401  (must run before flashinfer is imported)

flashinfer = pytest.importorskip("flashinfer")
from tests.reference_attention import reference_decode_attention  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM = 16, 8, 128
DTYPE = torch.bfloat16
# bf16 has an 8-bit mantissa (relative step ~0.4%). Output values are O(1) averages,
# so 1e-2 abs/rel leaves room for rounding but still catches real bugs (wrong head
# mapping, wrong scale, missing tokens give errors of order 0.1-1).
ATOL = RTOL = 1e-2


def test_flashinfer_uses_venv_cuda_13_2():
    from flashinfer.jit.cpp_ext import get_cuda_path, get_cuda_version

    assert ".venv" in get_cuda_path(), get_cuda_path()
    assert str(get_cuda_version()) == "13.2"


@pytest.mark.parametrize("module", ["qengine.sampling", "qengine.engine.llm_engine"])
def test_any_qengine_import_sets_venv_cuda_first(module):
    """Regression (phase 4): qengine/sampling/sampler.py imported flashinfer at module level
    before CUDA_HOME was set, FlashInfer cached /usr/local/cuda (13.3) and rebuilt six JIT
    modules with it. Now qengine/__init__.py sets the environment, so importing any qengine
    module first must leave FlashInfer pointed at the venv toolkit. Fresh interpreter: this
    test process has set CUDA_HOME already."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (f"import {module}\n"
            "from flashinfer.jit.cpp_ext import get_cuda_path\n"
            "print(get_cuda_path())")
    env = {k: v for k, v in os.environ.items() if k != "CUDA_HOME"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert ".venv" in out.stdout.strip().splitlines()[-1], out.stdout


@pytest.mark.parametrize("kv_len", [1, 37, 1024, 4096])
def test_single_decode_matches_reference(kv_len):
    torch.manual_seed(0)
    q = torch.randn(NUM_QO_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)
    k = torch.randn(kv_len, NUM_KV_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)
    v = torch.randn(kv_len, NUM_KV_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)

    out = flashinfer.single_decode_with_kv_cache(q, k, v, kv_layout="NHD")

    torch.testing.assert_close(out, reference_decode_attention(q, k, v), atol=ATOL, rtol=RTOL)


def test_batch_paged_decode_matches_reference():
    """Three requests of different lengths whose KV lives in scattered pages.

    Paged KV cache in one picture (page_size = 4, for illustration):

        physical pages:  [p0][p1][p2][p3][p4][p5] ...   one big preallocated pool
        request A:        p5 -> p1 -> p3             (pages need not be contiguous)
        request B:        p0 -> p4

    indptr / indices describe that mapping (a CSR "list of lists"):
        indices = [5, 1, 3, 0, 4]   (pages of A, then pages of B)
        indptr  = [0, 3, 5]         (A owns indices[0:3], B owns indices[3:5])
        last_page_len = how many slots of each request's last page are filled
    """
    torch.manual_seed(0)
    page_size = 16
    kv_lens = [5, 100, 257]  # partial last pages on purpose: 5 % 16, 100 % 16, 257 % 16
    pages_per_req = [(n + page_size - 1) // page_size for n in kv_lens]
    total_pages = sum(pages_per_req)

    # Give pages to requests in a shuffled order, so the test fails if the kernel
    # ignored `indices` and simply read pages 0, 1, 2, ... in order.
    perm = torch.randperm(total_pages, dtype=torch.int32)
    indptr = torch.tensor([0] + pages_per_req, dtype=torch.int32).cumsum(0).to(torch.int32)
    last_page_len = torch.tensor([(n - 1) % page_size + 1 for n in kv_lens], dtype=torch.int32)

    # NHD paged layout: [num_pages, 2 (K and V), page_size, num_kv_heads, head_dim]
    kv_cache = torch.randn(total_pages, 2, page_size, NUM_KV_HEADS, HEAD_DIM,
                           device="cuda", dtype=DTYPE)
    q = torch.randn(len(kv_lens), NUM_QO_HEADS, HEAD_DIM, device="cuda", dtype=DTYPE)

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
    wrapper.plan(
        indptr.cuda(), perm.cuda(), last_page_len.cuda(),
        NUM_QO_HEADS, NUM_KV_HEADS, HEAD_DIM, page_size,
        pos_encoding_mode="NONE", q_data_type=DTYPE, kv_data_type=DTYPE,
    )
    out = wrapper.run(q, kv_cache)

    for i, n in enumerate(kv_lens):
        # Rebuild request i's contiguous K/V by following its page list, then trim to n tokens.
        pages = perm[indptr[i]:indptr[i + 1]].long()
        k = kv_cache[pages, 0].reshape(-1, NUM_KV_HEADS, HEAD_DIM)[:n]
        v = kv_cache[pages, 1].reshape(-1, NUM_KV_HEADS, HEAD_DIM)[:n]
        torch.testing.assert_close(out[i], reference_decode_attention(q[i], k, v),
                                   atol=ATOL, rtol=RTOL, msg=lambda m: f"request {i}: {m}")
