"""Phase 2, sub-step 5: fused kernels vs the eager torch ops they replace.

Tolerance (phase-2 plan, section 8, sub-step 5 entry; replaces "1 bf16 step"):
  * every bf16 output element within 2 bf16 steps of the torch result. A different fp32
    summation order can move the normalized value by 1 step; the weight multiply that follows
    rounds again and can turn that into 2 steps of the output (measured on real activations);
  * on real model activations, no more elements may differ from the fp64-ideal result than
    torch's own output does: the kernel may round differently, never less accurately.
  * RoPE outputs (QK-Norm + RoPE): the 2 steps are counted at the magnitude of the rotated
    PAIR (x_j, x_j+64), not of the single output. RoPE outputs a*cos - b*sin; where the two
    terms nearly cancel, an output can be tiny while its rounding error is set by |a|, |b|
    (measured: 2.00 steps at pair scale, but up to 128 "steps" of a near-zero output).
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


def _rope_pair_steps(out, ref):
    """|out - ref| in bf16 steps at the magnitude of each rotated pair (NeoX: j with j + D/2)."""
    r = ref.float()
    half = r.shape[-1] // 2
    pair = torch.sqrt(r[..., :half] ** 2 + r[..., half:] ** 2)
    pair = torch.cat([pair, pair], dim=-1)
    return (out.float() - r).abs() / bf16_ulp(pair)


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
    model, _ = build_model("models/Qwen3-1.7B", "cuda", torch.bfloat16, engine=EngineConfig(norm_backend="torch", qk_norm_rope_backend="torch", act_backend="torch"))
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


# ---------------- SiLU x mul ----------------

def test_triton_silu_mul_all_bf16_values():
    """Every one of the 65536 bf16 bit patterns as the gate (NaN/inf included), times random
    `up` values: must be bit-identical to eager torch (same expf, IEEE division, same roundings)."""
    import torch.nn.functional as F

    from qengine.kernels.silu_mul import silu_mul

    gate = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.bfloat16)
    gate = gate.view(64, 1024)
    up = torch.randn(64, 1024, device="cuda").to(torch.bfloat16)
    ref = F.silu(gate) * up
    out = silu_mul(torch.cat([gate, up], dim=1))
    same = (out == ref) | (out.isnan() & ref.isnan())
    assert same.all(), f"{(~same).sum().item()} of {same.numel()} differ"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("T,I", [(1, 6144), (37, 6144), (3, 3072), (2, 1000)])
def test_triton_silu_mul_matches_torch(T, I, dtype):
    import torch.nn.functional as F

    from qengine.kernels.silu_mul import silu_mul

    gu = (torch.randn(T, 2 * I, device="cuda") * 4).to(dtype)
    gate, up = gu.chunk(2, dim=-1)
    ref = F.silu(gate) * up
    assert torch.equal(silu_mul(gu), ref)


# ---------------- QK-Norm + RoPE ----------------

def _torch_qk_norm_rope(qkv, qw, kw, cos, sin, hq, hkv, eps):
    """The eager path of Qwen3Attention (fused weights): split, q_norm/k_norm, apply_rope."""
    from qengine.model.layers import apply_rope

    T, D = qkv.shape[0], qw.shape[0]
    q, k, v = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
    qn, kn = RMSNorm(D, eps).to(qkv), RMSNorm(D, eps).to(qkv)
    qn.weight.data.copy_(qw)
    kn.weight.data.copy_(kw)
    q = apply_rope(qn(q.reshape(T, hq, D)), cos, sin)
    k = apply_rope(kn(k.reshape(T, hkv, D)), cos, sin)
    return q, k, v.clone()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("T,start", [(1, 0), (1, 4000), (9, 100), (512, 0)])
def test_triton_qk_norm_rope_matches_torch(T, start, dtype):
    from qengine.kernels.qk_norm_rope import qk_norm_rope_
    from qengine.model.layers import RotaryEmbedding

    hq, hkv, D = 16, 8, 128
    g = torch.Generator(device="cuda").manual_seed(1)
    qkv = (torch.randn(T, (hq + 2 * hkv) * D, device="cuda", generator=g) * 3).to(dtype)
    qw = (torch.rand(D, device="cuda", generator=g) * 2).to(dtype)
    kw = (torch.rand(D, device="cuda", generator=g) * 2).to(dtype)
    rope = RotaryEmbedding(D, 1_000_000.0).to("cuda")
    rope.precompute(start + T, dtype)
    cos, sin = rope.table_slice(start, T)
    ref_q, ref_k, ref_v = _torch_qk_norm_rope(qkv, qw, kw, cos, sin, hq, hkv, EPS)
    qk_norm_rope_(qkv, qw, kw, cos, sin, hq, hkv, EPS)
    q, k, v = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
    assert torch.equal(v, ref_v)  # V must not be touched
    for ours, ref in ((q.reshape(T, hq, D), ref_q), (k.reshape(T, hkv, D), ref_k)):
        if dtype == torch.bfloat16:
            steps = _rope_pair_steps(ours, ref).max().item()
            assert steps <= 2.0, f"max {steps:.2f} bf16 steps (pair scale)"
        else:
            torch.testing.assert_close(ours, ref, atol=1e-5, rtol=1e-5)
        print(f"T={T} start={start} {dtype}: {(ours == ref).float().mean():.2%} bit-identical")


def test_triton_qk_norm_rope_real_activations(monkeypatch):
    """Every attention layer of a 1.7B prefill: fused kernel vs eager torch vs an fp64-ideal
    result (exact per-head variance, then HF's bf16 roundings for weight and RoPE)."""
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.kernels.qk_norm_rope import qk_norm_rope_
    from qengine.model.layers import apply_rope
    from qengine.model.qwen3 import Qwen3Attention, build_model
    from qengine.tokenizer import Qwen3Tokenizer

    tok = Qwen3Tokenizer("models/Qwen3-1.7B")
    ids = tok.encode(open("CLAUDE.md").read())[:500]
    model, _ = build_model("models/Qwen3-1.7B", "cuda", torch.bfloat16,
                           engine=EngineConfig(norm_backend="torch", qk_norm_rope_backend="torch",
                                               act_backend="torch"))
    cache = KVCache(model.cfg, 1024, "cuda", torch.bfloat16)
    model.model.rotary_emb.precompute(1024, torch.bfloat16)
    totals = {"n": 0, "torch_wrong": 0, "triton_wrong": 0, "max_steps": 0.0, "calls": 0}

    def ideal(x, w, eps, cos, sin):
        xd = x.double()
        normed = (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
        return apply_rope((w.float() * normed.float()).to(x.dtype), cos, sin)

    eager_qkv = Qwen3Attention.qkv_proj_norm_rope

    def spy(self, x, cos, sin, *rest):
        q, k, v = eager_qkv(self, x, cos, sin, *rest)  # what the model uses (eager torch)
        qkv = self.qkv_proj(x)
        T = x.shape[0]
        raw_q, raw_k, _ = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        ideal_q = ideal(raw_q.reshape(T, -1, self.head_dim), self.q_norm.weight, self.q_norm.eps, cos, sin)
        ideal_k = ideal(raw_k.reshape(T, -1, self.head_dim), self.k_norm.weight, self.k_norm.eps, cos, sin)
        qk_norm_rope_(qkv, self.q_norm.weight, self.k_norm.weight, cos, sin,
                      self.num_heads, self.num_kv_heads, self.q_norm.eps)
        fq, fk, _ = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        for ours, ref, best in ((fq.reshape(q.shape), q, ideal_q), (fk.reshape(k.shape), k, ideal_k)):
            totals["n"] += ref.numel()
            totals["torch_wrong"] += (ref != best).sum().item()
            totals["triton_wrong"] += (ours != best).sum().item()
            steps = _rope_pair_steps(ours, ref).max().item()
            totals["max_steps"] = max(totals["max_steps"], steps)
        totals["calls"] += 1
        return q, k, v

    monkeypatch.setattr(Qwen3Attention, "qkv_proj_norm_rope", spy)
    model(torch.tensor(ids, device="cuda"), kv_cache=cache, start_pos=0, last_only=True)
    n_layers = model.cfg.num_hidden_layers
    print(f"\n{totals['calls']} layers, {totals['n']:,} q/k elements: differ from fp64 ideal: "
          f"torch {totals['torch_wrong']}, triton {totals['triton_wrong']}; "
          f"max triton-vs-torch {totals['max_steps']:.2f} bf16 steps (pair scale)")
    del model, cache
    torch.cuda.empty_cache()
    assert totals["calls"] == n_layers
    assert totals["max_steps"] <= 2.0
    assert totals["triton_wrong"] <= totals["torch_wrong"]


# ---------------- FlashInfer backends (optional, not the default) ----------------

def test_flashinfer_backends_characterized():
    """norm_backend / act_backend = "flashinfer" run and stay close to eager torch, but they do
    NOT keep HF's rounding points (weight multiplied before rounding, silu not rounded before
    the multiply), so they miss the 2-step / fp64-ideal criteria our Triton kernels meet
    (sub-step 5c: 3.00 steps, ~35% of outputs off the HF-ideal). That is why they are options,
    not defaults. Bounds below are the measured ones, to catch a regression."""
    import torch.nn.functional as F

    from qengine.model.layers.mlp import SwiGLUMLP

    x, res, w = _inputs(64, 2048, torch.bfloat16)
    ref_y, ref_h = _torch_add_rmsnorm(x, res, w)
    norm = RMSNorm(2048, EPS, backend="flashinfer").to(device="cuda", dtype=torch.bfloat16)
    norm.weight.data.copy_(w)
    y, h = norm.add_forward(x.clone(), res.clone())
    assert torch.equal(h, ref_h)
    assert ((y.float() - ref_y.float()).abs() / bf16_ulp(ref_y.float())).max() <= 3.0

    mlp = SwiGLUMLP(256, 512, fused=True, act_backend="flashinfer").to(device="cuda", dtype=torch.bfloat16)
    gu = (torch.randn(7, 1024, device="cuda") * 4).to(torch.bfloat16)
    from qengine.model.layers.attention import _fi

    g, u = gu.chunk(2, dim=-1)
    ref = F.silu(g) * u
    out = _fi().activation.silu_and_mul(gu)
    assert ((out.float() - ref.float()).abs() / bf16_ulp(ref.float())).max() <= 1.0
    assert mlp.act_backend == "flashinfer"


@pytest.mark.parametrize("T,start", [(1, 0), (1, 4000), (9, 100)])
def test_triton_qk_norm_rope_writes_kv_cache(T, start):
    """With cache slabs + GPU positions the kernel also writes the rotated K and the raw V to
    rows positions[t]; q/k in qkv are the same as without the cache write; no other cache row
    is touched."""
    from qengine.kernels.qk_norm_rope import qk_norm_rope_
    from qengine.model.layers import RotaryEmbedding

    hq, hkv, D, max_len = 16, 8, 128, 4096
    g = torch.Generator(device="cuda").manual_seed(2)
    qkv = (torch.randn(T, (hq + 2 * hkv) * D, device="cuda", generator=g) * 3).to(torch.bfloat16)
    qw = (torch.rand(D, device="cuda", generator=g) * 2).to(torch.bfloat16)
    kw = (torch.rand(D, device="cuda", generator=g) * 2).to(torch.bfloat16)
    rope = RotaryEmbedding(D, 1_000_000.0).to("cuda")
    rope.precompute(max_len, torch.bfloat16)
    cos, sin = rope.table_slice(start, T)
    k_cache = torch.full((max_len, hkv, D), 7.0, device="cuda", dtype=torch.bfloat16)  # sentinel
    v_cache = torch.full_like(k_cache, 7.0)
    plain = qkv.clone()
    qk_norm_rope_(plain, qw, kw, cos, sin, hq, hkv, EPS)  # no cache write: the reference
    pos = torch.arange(start, start + T, device="cuda")
    qk_norm_rope_(qkv, qw, kw, cos, sin, hq, hkv, EPS, k_cache, v_cache, pos)
    assert torch.equal(qkv, plain)
    _, k_ref, v_ref = plain.split([hq * D, hkv * D, hkv * D], dim=-1)
    assert torch.equal(k_cache[start:start + T], k_ref.reshape(T, hkv, D))
    assert torch.equal(v_cache[start:start + T], v_ref.reshape(T, hkv, D))
    untouched = torch.ones(max_len, dtype=torch.bool)
    untouched[start:start + T] = False
    assert (k_cache[untouched] == 7.0).all() and (v_cache[untouched] == 7.0).all()
