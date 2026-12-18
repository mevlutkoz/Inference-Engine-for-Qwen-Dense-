"""Batch-invariant matmul (phase 3, sub-step 6): a row's output must be bit-identical whatever
the number of rows and the row's position, and as accurate as cuBLAS."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from qengine.kernels.bi_matmul import CONFIG_LARGE_M, CONFIG_SMALL_M, SMALL_M_MAX, bi_matmul

cfg = json.loads(Path("models/Qwen3-1.7B/config.json").read_text())
H, I = cfg["hidden_size"], cfg["intermediate_size"]
QKV = (cfg["num_attention_heads"] + 2 * cfg["num_key_value_heads"]) * cfg["head_dim"]
SHAPES = [(QKV, H), (H, cfg["num_attention_heads"] * cfg["head_dim"]), (2 * I, H), (H, I),
          (cfg["vocab_size"], H)]
MS = [1, 2, 7, 16, 63, 64, 65, 300, 2048]


@pytest.fixture(scope="module", params=SHAPES, ids=["qkv", "o", "gate_up", "down", "lm_head"])
def wx(request):
    N, K = request.param
    g = torch.Generator(device="cuda").manual_seed(N + K)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    x = torch.randn(max(MS), K, device="cuda", generator=g).to(torch.bfloat16)
    return w, x


def test_rows_do_not_depend_on_batch_size_or_position(wx):
    w, x = wx
    ref = bi_matmul(x, w)  # all 2048 rows at once
    for M in MS:
        assert torch.equal(bi_matmul(x[:M], w), ref[:M]), f"M={M}"
    # the same rows in another order, and one row moved into another tile position
    perm = torch.randperm(300, device="cuda")
    assert torch.equal(bi_matmul(x[perm], w), ref[perm])
    for M in (1, 5, 64, 100):
        assert torch.equal(bi_matmul(x[150:150 + M], w), ref[150:150 + M])


def test_both_tile_configs_compute_the_same_bits(wx):
    """The kernel switches tile configuration at M > SMALL_M_MAX; invariance across that switch
    rests on both configurations running the same K reduction chain. Checked on every shape,
    on rows that sit at different tile positions."""
    w, x = wx
    for rows in (x[:SMALL_M_MAX], x[:300]):
        assert torch.equal(bi_matmul(rows, w, config=CONFIG_SMALL_M), bi_matmul(rows, w, config=CONFIG_LARGE_M))


def test_cublas_is_not_batch_invariant_here(wx):
    """Why the kernel exists: the same check fails for F.linear on at least one shape/size
    (reported, not asserted per shape: cuBLAS may happen to be invariant for some shapes)."""
    w, x = wx
    ref = F.linear(x, w)
    differ = [M for M in MS if not torch.equal(F.linear(x[:M], w), ref[:M])]
    print(f"\ncuBLAS rows differ from the M=2048 result at M in {differ}")


def test_accuracy_matches_cublas(wx):
    w, x = wx
    exact = x[:300].double() @ w.double().t()
    err_bi = (bi_matmul(x[:300], w).double() - exact).abs().max().item()
    err_cb = (F.linear(x[:300], w).double() - exact).abs().max().item()
    # both round an fp32 accumulator to bf16 once: the errors must be of the same size
    assert err_bi <= 1.5 * err_cb, (err_bi, err_cb)


def test_3d_input_and_out():
    w = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(3, 5, 128, device="cuda", dtype=torch.bfloat16)
    out = torch.empty(15, 256, device="cuda", dtype=torch.bfloat16)
    y = bi_matmul(x, w, out=out)
    assert y.shape == (3, 5, 256) and y.data_ptr() == out.data_ptr()
    assert torch.equal(y.view(15, 256), bi_matmul(x.view(15, 128), w))
