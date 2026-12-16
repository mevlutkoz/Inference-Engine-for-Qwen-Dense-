"""Phase 2, sub-step 5: fused kernels vs the eager torch ops they replace.

Tolerance (phase-2 plan, section 8, sub-step 5 entry; replaces "1 bf16 step"):
  * every bf16 output element within 2 bf16 steps of the torch result. A different fp32
    summation order can move the normalized value by 1 step; the weight multiply that follows
    rounds again and can turn that into 2 steps of the output (measured on real activations);
  * on real model activations, no more elements may differ from the fp64-ideal result than
    torch's own output does: the kernel may round differently, never less accurately.
A real bug (wrong eps, weight multiplied in the wrong place, residual not added) is caught by
the second check and by the engine greedy test.
"""

import pytest
import torch

from qengine.model.compare import bf16_ulp
from qengine.model.layers import RMSNorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

EPS = 1e-6


def _inputs(T, N, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Residual streams of real LLMs have a few huge channels (outliers of several hundred);
    # include some so the sum of squares is dominated by them, as in the real model.
    res = torch.randn(T, N, device="cuda", generator=g) * 2
    res[:, :: max(N // 8, 1)] *= 100
    x = torch.randn(T, N, device="cuda", generator=g)
    w = torch.rand(N, device="cuda", generator=g) * 2  # Qwen3 norm gains are positive, ~0-2
    return x.to(dtype), res.to(dtype), w.to(dtype)


def _torch_add_rmsnorm(x, res, w):
    norm = RMSNorm(w.shape[0], EPS).to(device=w.device, dtype=w.dtype)
    norm.weight.data.copy_(w)
    h = x + res  # the eager bf16 residual add of the decoder layer
    return norm(h), h


def _check(out, ref, dtype):
    if dtype == torch.bfloat16:
        diff = (out.float() - ref.float()).abs()
        steps = diff / bf16_ulp(ref.float())
        assert steps.max().item() <= 2.0, f"max {steps.max().item():.2f} bf16 steps"
        return (diff == 0).float().mean().item()
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)  # fp32: only summation order differs
    return (out == ref).float().mean().item()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("T,N", [(1, 2048), (7, 2048), (512, 2048), (3, 1024), (5, 1000), (4, 128)])
def test_triton_add_rmsnorm_matches_torch(T, N, dtype):
    from qengine.kernels.add_rmsnorm import fused_add_rmsnorm_

    x, res, w = _inputs(T, N, dtype)
    ref_y, ref_h = _torch_add_rmsnorm(x, res, w)
    x_ptr, res_ptr = x.data_ptr(), res.data_ptr()
    fused_add_rmsnorm_(x, res, w, EPS)
    assert x.data_ptr() == x_ptr and res.data_ptr() == res_ptr  # really in place
    # The new residual is one rounded add: it must be bit-identical, not just close.
    assert torch.equal(res, ref_h)
    identical = _check(x, ref_y, dtype)
    print(f"T={T} N={N} {dtype}: {identical:.2%} of outputs bit-identical")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_rmsnorm_no_residual(dtype):
    from qengine.kernels.add_rmsnorm import rmsnorm

    x, _, w = _inputs(9, 2048, dtype)
    x_before = x.clone()
    norm = RMSNorm(2048, EPS).to(device="cuda", dtype=dtype)
    norm.weight.data.copy_(w)
    y = rmsnorm(x, w, EPS)
    assert torch.equal(x, x_before)  # out of place: the input (the residual) is untouched
    _check(y, norm(x), dtype)


def test_triton_add_rmsnorm_strided_rows():
    """Rows with a stride larger than the width (e.g. a slice of a wider buffer) are handled."""
    from qengine.kernels.add_rmsnorm import fused_add_rmsnorm_

    big_x, big_res, w = _inputs(6, 4096, torch.bfloat16)
    x, res = big_x[:, :2048], big_res[:, 1024:3072]
    w = w[:2048].contiguous()
    ref_y, ref_h = _torch_add_rmsnorm(x.clone(), res.clone(), w)
    untouched = big_x[:, 2048:].clone()
    fused_add_rmsnorm_(x, res, w, EPS)
    assert torch.equal(res, ref_h)
    _check(x, ref_y, torch.bfloat16)
    assert torch.equal(big_x[:, 2048:], untouched)  # no write outside the slice


def test_triton_add_rmsnorm_real_activations(monkeypatch):
    """Every add+norm call of a 1.7B prefill (~500 tokens, residual outliers up to ~15000):
    fused kernel vs eager torch vs an fp64-ideal result (exact variance, then the same bf16
    roundings as HF: normalize -> bf16 -> times weight -> bf16)."""
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.kernels.add_rmsnorm import fused_add_rmsnorm_
    from qengine.model.qwen3 import build_model
    from qengine.tokenizer import Qwen3Tokenizer

    tok = Qwen3Tokenizer("models/Qwen3-1.7B")
    ids = tok.encode(open("CLAUDE.md").read())[:500]
    model, _ = build_model("models/Qwen3-1.7B", "cuda", torch.bfloat16, engine=EngineConfig(norm_backend="torch"))
    cache = KVCache(model.cfg, 1024, "cuda", torch.bfloat16)
    model.model.rotary_emb.precompute(1024, torch.bfloat16)

    eager = RMSNorm.add_forward
    totals = {"n": 0, "torch_wrong": 0, "triton_wrong": 0, "max_steps": 0.0, "calls": 0}

    def spy(self, x, residual):
        xt, rt = x.clone(), residual.clone()
        y, h = eager(self, x, residual)  # eager torch: what the model actually uses
        fused_add_rmsnorm_(xt, rt, self.weight, self.eps)
        assert torch.equal(rt, h)
        hd = h.double()
        normed = (hd * torch.rsqrt(hd.pow(2).mean(-1, keepdim=True) + self.eps)).to(h.dtype)
        ideal = (self.weight.float() * normed.float()).to(h.dtype)
        totals["n"] += h.numel()
        totals["calls"] += 1
        totals["torch_wrong"] += (y != ideal).sum().item()
        totals["triton_wrong"] += (xt != ideal).sum().item()
        steps = ((xt.float() - y.float()).abs() / bf16_ulp(y.float())).max().item()
        totals["max_steps"] = max(totals["max_steps"], steps)
        return y, h

    monkeypatch.setattr(RMSNorm, "add_forward", spy)
    model(torch.tensor(ids, device="cuda"), kv_cache=cache, start_pos=0, last_only=True)
    print(f"\n{totals['calls']} add+norm calls, {totals['n']:,} elements: differ from fp64 ideal: "
          f"torch {totals['torch_wrong']}, triton {totals['triton_wrong']}; "
          f"max triton-vs-torch {totals['max_steps']:.0f} bf16 steps")
    n_layers = model.cfg.num_hidden_layers
    del model, cache
    torch.cuda.empty_cache()
    # Layer 0's input norm has nothing to add (first_forward); every other norm is an add+norm:
    # 27 input norms + 28 post-attention norms + the final norm = 2 x 28.
    assert totals["calls"] == 2 * n_layers
    assert totals["max_steps"] <= 2.0
    assert totals["triton_wrong"] <= totals["torch_wrong"]
