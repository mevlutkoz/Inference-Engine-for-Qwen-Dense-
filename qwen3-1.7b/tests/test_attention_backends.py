"""FlashInfer attention vs our torch attention (phase 2, sub-step 4).

Tolerance (fixed in docs/phase-2-plan.md): atol = rtol = 1e-2, the phase 0 FlashInfer bound. As in
phase 0, the reference is computed in fp32 (TF32 off) from the SAME bf16 inputs: here our torch
attention run in fp32. Comparing against our bf16 torch path instead would compare two rounded
results: that path rounds the softmax probabilities to bf16 before P@V (as HF eager does) and is
measurably LESS accurate than FlashInfer (up to 2e-2 vs 9e-3 from fp32, sub-step 4 notes).
Extra check: FlashInfer must not be less accurate than our bf16 torch path.
"""

import pytest
import torch

from qengine.config import Qwen3Config
from qengine.model.compare import strict_fp32
from qengine.model.layers.attention import flashinfer_attention
from qengine.model.qwen3 import cached_attention

CFG = Qwen3Config.from_model_dir("models/Qwen3-1.7B")


def _qkv(tq, tk, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    mk = lambda *s: torch.randn(*s, device="cuda", generator=g).to(torch.bfloat16)  # noqa: E731
    H, Hk, D = CFG.num_attention_heads, CFG.num_key_value_heads, CFG.head_dim
    return mk(tq, H, D), mk(tk, Hk, D), mk(tk, Hk, D)


@pytest.mark.parametrize("tq,tk", [
    (1, 1), (1, 37), (1, 1024), (1, 4096),      # decode
    (16, 16), (512, 512), (2048, 2048),         # prefill
    (7, 300), (128, 1000),                      # prefill chunk after cached history
])
def test_flashinfer_matches_torch(tq, tk):
    q, k, v = _qkv(tq, tk, tq * 10007 + tk)
    scale = CFG.head_dim ** -0.5
    out = flashinfer_attention(q, k, v, scale)
    with strict_fp32():
        ref = cached_attention(q.float(), k.float(), v.float(), scale)
    torch_bf16 = cached_attention(q, k, v, scale)
    assert out.shape == ref.shape == (tq, CFG.num_attention_heads, CFG.head_dim)
    err_fi = (out.float() - ref).abs().max().item()
    err_torch = (torch_bf16.float() - ref).abs().max().item()
    print(f"\n({tq},{tk}) max abs error vs fp32: flashinfer {err_fi:.2e}, torch bf16 {err_torch:.2e}")
    torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)
    assert err_fi <= err_torch


def test_flashinfer_gqa_order():
    # Pitfall 5 for the new backend: with one key, output head h = v of KV head h // groups.
    H, Hk, D = CFG.num_attention_heads, CFG.num_key_value_heads, CFG.head_dim
    q = torch.randn(1, H, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, Hk, D, device="cuda", dtype=torch.bfloat16)
    v = torch.arange(Hk, device="cuda", dtype=torch.bfloat16)[None, :, None].expand(1, Hk, D).contiguous()
    out = flashinfer_attention(q, k, v, 1.0)
    for h in range(H):
        assert torch.all(out[0, h] == h // (H // Hk))


def test_flashinfer_is_causal():
    # Changing the last key/value must not change any earlier query's output.
    q, k, v = _qkv(64, 64, 1)
    a = flashinfer_attention(q, k, v, 0.1)
    k2, v2 = k.clone(), v.clone()
    k2[-1] += 3
    v2[-1] -= 3
    b = flashinfer_attention(q, k2, v2, 0.1)
    assert torch.equal(a[:-1], b[:-1])
    assert not torch.equal(a[-1], b[-1])
