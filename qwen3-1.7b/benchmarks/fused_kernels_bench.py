"""Phase 2, sub-step 5c: our Triton kernels vs FlashInfer fused ops vs torch.compile vs eager.

For each fused op (residual-add + RMSNorm, QK-Norm + RoPE, SiLU x mul):
  * accuracy on REAL activations (every layer of a 972-token 1.7B prefill): how many outputs
    differ from an fp64-ideal result that keeps HF's bf16 rounding points (same definition as
    tests/test_fused_kernels.py), and the max distance to eager torch in bf16 steps;
  * speed at decode shape (T = 1) and prefill shape (T = 972), measured two ways:
      eager  = back-to-back calls from Python: what the engine pays today (CPU launch cost
               + GPU time; at T = 1 the CPU side dominates);
      graph  = the same calls captured in a CUDA graph and replayed: GPU time only (what
               remains after sub-step 6).
    Warmup, 5 repetitions, median.

Usage:  uv run python benchmarks/fused_kernels_bench.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import qengine.cuda_env  # noqa: E402,F401  (FlashInfer JIT needs it first)
from qengine.cache.kv_cache import KVCache  # noqa: E402
from qengine.config import EngineConfig  # noqa: E402
from qengine.kernels.add_rmsnorm import fused_add_rmsnorm_  # noqa: E402
from qengine.kernels.qk_norm_rope import qk_norm_rope_  # noqa: E402
from qengine.kernels.silu_mul import silu_mul  # noqa: E402
from qengine.model.compare import bf16_ulp  # noqa: E402
from qengine.model.layers import RMSNorm, apply_rope  # noqa: E402
from qengine.model.layers.mlp import SwiGLUMLP  # noqa: E402
from qengine.model.qwen3 import Qwen3Attention, build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402
from test_kv_cache import _prompts  # noqa: E402

M = "models/Qwen3-1.7B"
OUT = Path(__file__).parent / "results" / "fused_kernels.json"


def fi():
    from qengine.model.layers.attention import _fi

    return _fi()


# ------------------------------------------------------------------ capture real inputs

def capture():
    """Run one 972-token prefill with eager torch kernels and record the inputs of every
    fused op (moved to the CPU)."""
    tok = Qwen3Tokenizer(M)
    ids = _prompts(tok)["long_doc"]
    model, _ = build_model(M, "cuda", torch.bfloat16, engine=EngineConfig(
        norm_backend="torch", qk_norm_rope_backend="torch", act_backend="torch"))
    cache = KVCache(model.cfg, 2048, "cuda", torch.bfloat16)
    model.model.rotary_emb.precompute(2048, torch.bfloat16)
    rec = {"norm": [], "qk": [], "act": []}
    add_fwd, qk_fwd, mlp_fwd = RMSNorm.add_forward, Qwen3Attention.qkv_proj_norm_rope, SwiGLUMLP.forward

    def norm_spy(self, x, r):
        rec["norm"].append((x.cpu(), r.cpu(), self.weight.detach().cpu(), self.eps))
        return add_fwd(self, x, r)

    def qk_spy(self, x, cos, sin, *rest):
        rec["qk"].append((self.qkv_proj(x).cpu(), self.q_norm.weight.detach().cpu(),
                          self.k_norm.weight.detach().cpu(), cos.cpu(), sin.cpu(), self.q_norm.eps))
        return qk_fwd(self, x, cos, sin, *rest)

    def mlp_spy(self, x):
        rec["act"].append(self.gate_up_proj(x).cpu())
        return mlp_fwd(self, x)

    RMSNorm.add_forward, Qwen3Attention.qkv_proj_norm_rope, SwiGLUMLP.forward = norm_spy, qk_spy, mlp_spy
    with torch.no_grad():
        model(torch.tensor(ids, device="cuda"), kv_cache=cache, start_pos=0, last_only=True)
    RMSNorm.add_forward, Qwen3Attention.qkv_proj_norm_rope, SwiGLUMLP.forward = add_fwd, qk_fwd, mlp_fwd
    cfg = model.cfg
    del model, cache
    torch.cuda.empty_cache()
    return rec, cfg


# ------------------------------------------------------------------ implementations

def norm_eager(x, r, w, eps):
    h = x + r
    hf = h.float()
    y = hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + eps)
    return w * y.to(h.dtype), h


norm_compiled = torch.compile(norm_eager, dynamic=False)


def norm_triton(x, r, w, eps):
    fused_add_rmsnorm_(x, r, w, eps)
    return x, r


def norm_flashinfer(x, r, w, eps):
    fi().norm.fused_add_rmsnorm(x, r, w, eps)
    return x, r


NORM = {"eager torch": norm_eager, "torch.compile": norm_compiled, "our Triton": norm_triton,
        "FlashInfer": norm_flashinfer}


def act_eager(gu):
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


act_compiled = torch.compile(act_eager, dynamic=False)
ACT = {"eager torch": act_eager, "torch.compile": act_compiled, "our Triton": silu_mul,
       "FlashInfer": lambda gu: fi().activation.silu_and_mul(gu)}


def make_qk(hq, hkv, D):
    def qk_eager(qkv, qw, kw, cos, sin, eps, cache=None):
        T = qkv.shape[0]
        q, k, _ = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)

        def norm(x, w):
            xf = x.float()
            return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

        return (apply_rope(norm(q.reshape(T, hq, D), qw), cos, sin),
                apply_rope(norm(k.reshape(T, hkv, D), kw), cos, sin))

    qk_compiled = torch.compile(qk_eager, dynamic=False)

    def qk_triton(qkv, qw, kw, cos, sin, eps, cache=None):
        qk_norm_rope_(qkv, qw, kw, cos, sin, hq, hkv, eps)
        T = qkv.shape[0]
        q, k, _ = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
        return q.view(T, hq, D), k.view(T, hkv, D)

    def qk_flashinfer(qkv, qw, kw, cos, sin, eps, cache=None):
        """FlashInfer has no per-head QK-Norm + RoPE kernel (fused_qk_rmsnorm_rope normalizes
        ACROSS heads, for video DiTs): rmsnorm on [T*H, D] rows, then its RoPE kernel with a
        fp32 [max_len, D] cache = [cos half | sin half] (vLLM / SGLang layout)."""
        T = qkv.shape[0]
        q, k, _ = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
        qn = fi().norm.rmsnorm(q.reshape(T * hq, D), qw, eps)
        kn = fi().norm.rmsnorm(k.reshape(T * hkv, D), kw, eps)
        cos_sin_cache, positions = cache
        fi().rope.apply_rope_with_cos_sin_cache_inplace(
            positions, qn.view(T, hq * D), kn.view(T, hkv * D), D, cos_sin_cache, is_neox=True)
        return qn.view(T, hq, D), kn.view(T, hkv, D)

    return {"eager torch": qk_eager, "torch.compile": qk_compiled, "our Triton": qk_triton,
            "FlashInfer": qk_flashinfer}


# ------------------------------------------------------------------ fp64-ideal references

def ideal_norm(x, r, w, eps):
    h = (x.float() + r.float()).to(x.dtype)
    hd = h.double()
    n = (hd * torch.rsqrt(hd.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return (w.float() * n.float()).to(x.dtype)


def ideal_act(gu):
    g, u = gu.chunk(2, dim=-1)
    gd = g.double()
    return ((gd / (1 + torch.exp(-gd))).to(g.dtype).float() * u.float()).to(g.dtype)


def ideal_qk_one(x, w, eps, cos, sin):
    xd = x.double()
    n = (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
    return apply_rope((w.float() * n.float()).to(x.dtype), cos, sin)


def pair_steps(out, ref):
    r = ref.float()
    half = r.shape[-1] // 2
    pair = torch.sqrt(r[..., :half] ** 2 + r[..., half:] ** 2)
    return (out.float() - r).abs() / bf16_ulp(torch.cat([pair, pair], dim=-1))


# ------------------------------------------------------------------ timing

def time_eager(fn, make_args, calls=200, reps=5):
    args = make_args()
    for _ in range(20):
        fn(*args)
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(calls):
            fn(*args)
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) / calls * 1e6)
    return statistics.median(out)


def time_graph(fn, make_args, calls=50, reps=5):
    args = make_args()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm up on a side stream (required before capture)
        for _ in range(5):
            fn(*args)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn(*args)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize()
        out.append(start.elapsed_time(end) * 1e3 / calls)
    return statistics.median(out)


def timings(fn, make_args):
    res = {}
    for kind, f in (("eager", time_eager), ("graph", time_graph)):
        try:
            res[kind] = round(f(fn, make_args), 2)
        except Exception as e:  # report, do not hide
            res[kind] = f"failed: {type(e).__name__}"
            torch.cuda.synchronize()
    return res


# ------------------------------------------------------------------ main

@torch.no_grad()
def main():
    rec, cfg = capture()
    hq, hkv, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    QK = make_qk(hq, hkv, D)
    dev = "cuda"
    results = {}

    # FlashInfer RoPE cache: fp32 [max_len, D] = [cos(angle_0..63) | sin(angle_0..63)], built
    # from the same inv_freq; positions as int64.
    from qengine.model.layers import RotaryEmbedding

    rope = RotaryEmbedding(D, cfg.rope_theta).to(dev)
    cos32, sin32 = rope(torch.arange(2048, device=dev), torch.float32)
    fi_cache = torch.cat([cos32[:, : D // 2], sin32[:, : D // 2]], dim=-1).contiguous()

    def fi_extra(T):
        return (fi_cache, torch.arange(T, device=dev, dtype=torch.int64))

    # ---------------- accuracy
    for op, impls in (("add + RMSNorm", NORM), ("SiLU x mul", ACT), ("QK-Norm + RoPE", QK)):
        results[op] = {}
        for name, fn in impls.items():
            wrong, total, max_steps = 0, 0, 0.0
            if op == "add + RMSNorm":
                for x, r, w, eps in rec["norm"]:
                    x, r, w = x.to(dev), r.to(dev), w.to(dev)
                    ref_y, _ = norm_eager(x, r, w, eps)
                    best = ideal_norm(x, r, w, eps)
                    y, _ = fn(x.clone(), r.clone(), w, eps)
                    wrong += (y != best).sum().item()
                    total += y.numel()
                    max_steps = max(max_steps, ((y.float() - ref_y.float()).abs() / bf16_ulp(ref_y.float())).max().item())
            elif op == "SiLU x mul":
                for gu in rec["act"]:
                    gu = gu.to(dev)
                    ref_y, best = act_eager(gu), ideal_act(gu)
                    y = fn(gu.clone())
                    wrong += (y != best).sum().item()
                    total += y.numel()
                    max_steps = max(max_steps, ((y.float() - ref_y.float()).abs() / bf16_ulp(ref_y.float())).max().item())
            else:
                for qkv, qw, kw, cos, sin, eps in rec["qk"]:
                    qkv, qw, kw, cos, sin = (t.to(dev) for t in (qkv, qw, kw, cos, sin))
                    T = qkv.shape[0]
                    ref_q, ref_k = QK["eager torch"](qkv.clone(), qw, kw, cos, sin, eps)
                    q_raw, k_raw, _ = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
                    best_q = ideal_qk_one(q_raw.reshape(T, hq, D), qw, eps, cos, sin)
                    best_k = ideal_qk_one(k_raw.reshape(T, hkv, D), kw, eps, cos, sin)
                    q, k = fn(qkv.clone(), qw, kw, cos, sin, eps, fi_extra(T))
                    for o, rf, b in ((q, ref_q, best_q), (k, ref_k, best_k)):
                        wrong += (o != b).sum().item()
                        total += o.numel()
                        max_steps = max(max_steps, pair_steps(o, rf).max().item())
            results[op][name] = {"ideal_mismatch": wrong, "elements": total, "max_steps_vs_eager": max_steps}
            print(f"{op:15s} {name:14s} differs from fp64 ideal: {wrong:9d} / {total:,}   "
                  f"max vs eager {max_steps:6.2f} bf16 steps", flush=True)

    # ---------------- speed
    print()
    x0, r0, w0, eps0 = rec["norm"][10]
    qkv0, qw0, kw0, cos0, sin0, _ = rec["qk"][10]
    gu0 = rec["act"][10]
    for T in (1, 972):
        for op, impls in (("add + RMSNorm", NORM), ("SiLU x mul", ACT), ("QK-Norm + RoPE", QK)):
            for name, fn in impls.items():
                if op == "add + RMSNorm":
                    def make(T=T):
                        return (x0[-T:].to(dev).clone(), r0[-T:].to(dev).clone(), w0.to(dev), eps0)
                elif op == "SiLU x mul":
                    def make(T=T):
                        return (gu0[-T:].to(dev).clone(),)
                else:
                    def make(T=T):
                        return (qkv0[-T:].to(dev).clone(), qw0.to(dev), kw0.to(dev), cos0[-T:].to(dev),
                                sin0[-T:].to(dev), eps0, fi_extra(T))
                t = timings(fn, make)
                results[op][name][f"us_T{T}"] = t
                print(f"T={T:4d} {op:15s} {name:14s} eager {t['eager']} us/call   graph {t['graph']} us/call",
                      flush=True)

    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
