"""Attention, decoder layer and model construction (pitfalls 2, 5, 6, 7, 10, 12, 15).

Unit-level comparisons use layer 0 of Qwen3-0.6B: there head_dim (128) != hidden/heads (64),
so a wrong head_dim or scale cannot hide. Tolerance (fixed in the phase 1 plan): fp32 with
TF32 off, max abs diff <= 1e-4 x max abs value. The mutant tests prove the comparison is
able to fail: each plants one classic bug and checks the test would catch it.
"""

import math

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3 import modeling_qwen3 as hf

import qengine.model.qwen3 as q3
from qengine.config import Qwen3Config
from qengine.model.compare import strict_fp32
from qengine.model.layers import RotaryEmbedding, apply_rope
from qengine.model.qwen3 import Qwen3Attention, Qwen3DecoderLayer, build_model, causal_attention

MODEL = "models/Qwen3-0.6B"
REL_TOL = 1e-4


@pytest.fixture(scope="module")
def cfg():
    return Qwen3Config.from_model_dir(MODEL)


@pytest.fixture(scope="module")
def hf_cfg():
    c = AutoConfig.from_pretrained(MODEL)
    c._attn_implementation = "eager"  # pitfall 21: reference uses eager attention, stated here
    return c


@pytest.fixture(scope="module")
def layer0():
    with safe_open(f"{MODEL}/model.safetensors", framework="pt", device="cuda") as f:
        return {k[len("model.layers.0."):]: f.get_tensor(k) for k in f.keys() if k.startswith("model.layers.0.")}


def _load(module, weights, prefix, dtype):
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(weights[prefix + name].to(dtype))


def _x(*shape, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, device="cuda").to(dtype)


def _hf_mask(T, dtype):
    # HF eager style: additive mask, dtype-min above the diagonal.
    m = torch.full((T, T), torch.finfo(dtype).min, device="cuda", dtype=dtype).triu(1)
    return m[None, None]


def _run_pair(cfg, hf_cfg, layer0, dtype, T=37, which="attn"):
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).cuda()
    pos = torch.arange(T, device="cuda")
    cos, sin = rope(pos, dtype)
    x = _x(T, cfg.hidden_size, dtype=dtype)
    if which == "attn":
        ours = Qwen3Attention(cfg).to("cuda", dtype)
        theirs = hf.Qwen3Attention(hf_cfg, 0).to("cuda", dtype)
        _load(ours, layer0, "self_attn.", dtype)
        _load(theirs, layer0, "self_attn.", dtype)
        with torch.no_grad():
            a = ours(x, cos, sin)
            b = theirs(x[None], (cos[None], sin[None]), _hf_mask(T, dtype))[0][0]
    else:
        ours = Qwen3DecoderLayer(cfg).to("cuda", dtype)
        theirs = hf.Qwen3DecoderLayer(hf_cfg, 0).to("cuda", dtype)
        _load(ours, layer0, "", dtype)
        _load(theirs, layer0, "", dtype)
        with torch.no_grad():
            a = ours(x, cos, sin)
            b = theirs(x[None], attention_mask=_hf_mask(T, dtype), position_embeddings=(cos[None], sin[None]))
            b = (b[0] if isinstance(b, tuple) else b)[0]
    return a, b


def _rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()


@pytest.mark.parametrize("which", ["attn", "layer"])
def test_fp32_matches_hf(cfg, hf_cfg, layer0, which):
    with strict_fp32():
        a, b = _run_pair(cfg, hf_cfg, layer0, torch.float32, which=which)
    rel = _rel(a, b)
    print(f"{which} fp32 rel diff = {rel:.3e}")
    assert rel <= REL_TOL


@pytest.mark.parametrize("which", ["attn", "layer"])
def test_bf16_matches_hf(cfg, hf_cfg, layer0, which):
    a, b = _run_pair(cfg, hf_cfg, layer0, torch.bfloat16, which=which)
    # Pitfall 10: the residual stream stays in the model dtype.
    assert a.dtype == torch.bfloat16
    print(f"{which} bf16 max abs diff = {(a.float() - b.float()).abs().max().item():.3e}")
    assert torch.equal(a, b), "same op order and kernels -> expected bit-identical"


# ---------- mutants: each classic bug must be detected by the fp32 comparison ----------

def _mutant_repeat_not_interleave(q, k, v, scale):
    # Wrong GQA order: (kv0, kv1, ..., kv7, kv0, kv1, ...) instead of (kv0, kv0, kv1, kv1, ...).
    g = q.shape[1] // k.shape[1]
    return _plain(q, k.repeat(1, g, 1), v.repeat(1, g, 1), scale)


def _plain(q, k, v, scale):
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    T = q.shape[1]
    s = (q @ k.transpose(1, 2)) * scale
    s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1), float("-inf"))
    return (F.softmax(s, -1, dtype=torch.float32).to(q.dtype) @ v).transpose(0, 1)


def _mutant_wrong_scale(q, k, v, scale):
    return causal_attention(q, k, v, 1.0 / math.sqrt(1024 // 16))  # hidden/heads instead of head_dim


def _mutant_no_mask(q, k, v, scale):
    g = q.shape[1] // k.shape[1]
    q, k, v = q.transpose(0, 1), k.repeat_interleave(g, 1).transpose(0, 1), v.repeat_interleave(g, 1).transpose(0, 1)
    s = (q @ k.transpose(1, 2)) * scale
    return (F.softmax(s, -1, dtype=torch.float32).to(q.dtype) @ v).transpose(0, 1)


@pytest.mark.parametrize("mutant", [_mutant_repeat_not_interleave, _mutant_wrong_scale, _mutant_no_mask])
def test_mutants_are_caught(cfg, hf_cfg, layer0, monkeypatch, mutant):
    monkeypatch.setattr(q3, "causal_attention", mutant)
    with strict_fp32():
        a, b = _run_pair(cfg, hf_cfg, layer0, torch.float32)
    rel = _rel(a, b)
    print(f"{mutant.__name__}: rel diff {rel:.3e}")
    assert rel > 100 * REL_TOL


def test_mutant_rope_before_qk_norm_is_caught(cfg, hf_cfg, layer0, monkeypatch):
    # Pitfall 2: QK-Norm must come before RoPE.
    def bad_forward(self, x, cos, sin):
        T = x.shape[0]
        q = self.q_norm(apply_rope(self.q_proj(x).view(T, self.num_heads, self.head_dim), cos, sin))
        k = self.k_norm(apply_rope(self.k_proj(x).view(T, self.num_kv_heads, self.head_dim), cos, sin))
        v = self.v_proj(x).view(T, self.num_kv_heads, self.head_dim)
        return self.o_proj(causal_attention(q, k, v, self.scale).reshape(T, -1))
    monkeypatch.setattr(Qwen3Attention, "forward", bad_forward)
    with strict_fp32():
        a, b = _run_pair(cfg, hf_cfg, layer0, torch.float32)
    assert _rel(a, b) > 100 * REL_TOL


# ---------- direct property tests ----------

def test_gqa_head_mapping(cfg):
    # Pitfall 5: with one token, softmax over one key is 1, so output head h == v of its KV head.
    Hq, Hk, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q, k = _x(1, Hq, D, dtype=torch.float32, seed=1), _x(1, Hk, D, dtype=torch.float32, seed=2)
    v = torch.arange(Hk, device="cuda", dtype=torch.float32)[None, :, None].expand(1, Hk, D).contiguous()
    out = causal_attention(q, k, v, 1.0)
    groups = Hq // Hk
    for h in range(Hq):
        assert torch.all(out[0, h] == h // groups), f"query head {h} used the wrong KV head"


def test_scale_from_head_dim(cfg):
    # Pitfall 6
    assert Qwen3Attention(cfg).scale == cfg.head_dim ** -0.5 != (cfg.hidden_size // cfg.num_attention_heads) ** -0.5


def test_qk_norm_weight_shape(cfg):
    # Pitfall 2: one [head_dim] weight shared by all heads.
    a = Qwen3Attention(cfg)
    assert a.q_norm.weight.shape == a.k_norm.weight.shape == (cfg.head_dim,)


def test_softmax_runs_in_fp32():
    # Pitfall 7: two bf16 scores that differ by less than bf16 resolution after scaling would
    # collapse; check that the probabilities are computed from fp32 exp/sum by comparing with
    # an explicit fp32 reference on a long row.
    T, H, D = 2048, 2, 128
    q, k, v = (_x(T, H, D, dtype=torch.bfloat16, seed=s) for s in (5, 6, 7))
    out = causal_attention(q, k, v, D ** -0.5)
    ref = _plain(q.float(), k.float(), v.float(), D ** -0.5)
    # bf16 inputs, fp32 softmax: error stays at bf16 output rounding level.
    assert ((out.float() - ref).abs().max() / ref.abs().max()).item() < 2e-2


def test_causal_future_does_not_change_past(cfg, hf_cfg, layer0):
    # Pitfall 7: changing the last token must leave every earlier output bit-identical.
    with strict_fp32():
        rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).cuda()
        T = 16
        cos, sin = rope(torch.arange(T, device="cuda"), torch.float32)
        layer = Qwen3DecoderLayer(cfg).to("cuda")
        _load(layer, layer0, "", torch.float32)
        x1 = _x(T, cfg.hidden_size, dtype=torch.float32)
        x2 = x1.clone()
        x2[-1] = _x(cfg.hidden_size, dtype=torch.float32, seed=9)
        with torch.no_grad():
            y1, y2 = layer(x1, cos, sin), layer(x2, cos, sin)
    assert torch.equal(y1[:-1], y2[:-1])
    assert not torch.equal(y1[-1], y2[-1])


def test_non_contiguous_input(cfg, layer0):
    # Pitfall 12: a strided (non-contiguous) input must give the same result.
    layer = Qwen3DecoderLayer(cfg).to("cuda", torch.bfloat16)
    _load(layer, layer0, "", torch.bfloat16)
    T = 10
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).cuda()
    cos, sin = rope(torch.arange(T, device="cuda"), torch.bfloat16)
    big = _x(T, 2 * cfg.hidden_size, dtype=torch.bfloat16)
    x_nc = big[:, ::2]
    assert not x_nc.is_contiguous()
    with torch.no_grad():
        assert torch.equal(layer(x_nc, cos, sin), layer(x_nc.contiguous(), cos, sin))


# ---------- construction + memory (pitfalls 14, 15) ----------

def test_build_1_7b_memory_equals_weights():
    model_dir = "models/Qwen3-1.7B"
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model, rep = build_model(model_dir, "cuda", torch.bfloat16)
    params = list(model.parameters())  # tied weight listed once
    param_bytes = sum(p.numel() * p.element_size() for p in params)
    used = torch.cuda.memory_allocated() - base
    peak = torch.cuda.max_memory_allocated() - base
    print(f"params {param_bytes / 2**30:.3f} GiB, allocated {used / 2**30:.3f} GiB, "
          f"peak {peak / 2**30:.3f} GiB, load {rep.seconds:.1f} s")
    assert all(p.dtype == torch.bfloat16 for p in params)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert rep.tied_lm_head_checked
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    # No fp32 copies, no second lm_head: memory = parameter bytes (+ < 16 MiB for small
    # buffers and allocator rounding). Peak during loading at most one extra tensor
    # (largest: embedding, 0.58 GiB) above that.
    assert used - param_bytes < 16 * 2**20
    assert peak - param_bytes < 0.6 * 2**30
    del model
    torch.cuda.empty_cache()
