"""Small layers vs the HF Qwen3 modules, with the same real weights (layer 0 of Qwen3-0.6B).

bf16 comparisons demand BIT-identical results: we mirror HF's op order and casts, and both
sides run the same CUDA kernels, so any difference means the op order differs.
Pitfalls covered: 3, 4 (RoPE), 8 (RMSNorm), 11 (Linear layout).
"""

import math

import pytest
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3 import modeling_qwen3 as hf

from qengine.config import Qwen3Config
from qengine.model.layers import LMHead, RMSNorm, RotaryEmbedding, SwiGLUMLP, VocabEmbedding, apply_rope

MODEL = "models/Qwen3-0.6B"
DTYPES = [torch.bfloat16, torch.float32]


@pytest.fixture(scope="module")
def cfg():
    return Qwen3Config.from_model_dir(MODEL)


@pytest.fixture(scope="module")
def hf_cfg():
    return AutoConfig.from_pretrained(MODEL)


def _weight(name):
    with safe_open(f"{MODEL}/model.safetensors", framework="pt", device="cuda") as f:
        return f.get_tensor(name)


def _x(*shape, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float32).to(dtype)


# ---------------- RMSNorm (pitfall 8) ----------------

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("wname,dim_key", [
    ("model.layers.0.input_layernorm.weight", "hidden_size"),
    ("model.layers.0.self_attn.q_norm.weight", "head_dim"),
])
def test_rmsnorm_bit_identical(cfg, dtype, wname, dim_key):
    dim = getattr(cfg, dim_key)
    w = _weight(wname).to(dtype)
    ours = RMSNorm(dim, cfg.rms_norm_eps).to("cuda", dtype)
    theirs = hf.Qwen3RMSNorm(dim, eps=cfg.rms_norm_eps).to("cuda", dtype)
    with torch.no_grad():
        ours.weight.copy_(w)
        theirs.weight.copy_(w)
    x = _x(37, dim, dtype=dtype) * 5
    with torch.no_grad():
        a, b = ours(x), theirs(x)
    assert a.dtype == dtype
    assert torch.equal(a, b)


def test_rmsnorm_op_order_matters_in_bf16(cfg):
    """Shows WHY we mirror the order: weight-multiply before the cast rounds differently."""
    dim = cfg.hidden_size
    w = _weight("model.layers.0.input_layernorm.weight")
    x = _x(37, dim, dtype=torch.bfloat16) * 5
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
    hf_order = w * normed.to(torch.bfloat16)
    other_order = (w.float() * normed).to(torch.bfloat16)
    assert not torch.equal(hf_order, other_order)


def test_rmsnorm_uses_config_eps(cfg):
    assert RMSNorm(8, cfg.rms_norm_eps).eps == cfg.rms_norm_eps == 1e-6


# ---------------- RoPE (pitfalls 3, 4) ----------------

def test_rope_inv_freq_bit_identical(cfg, hf_cfg):
    ours = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
    theirs = hf.Qwen3RotaryEmbedding(hf_cfg)
    assert ours.inv_freq.shape == (cfg.head_dim // 2,)
    assert torch.equal(ours.inv_freq, theirs.inv_freq)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rope_cos_sin_and_rotation_bit_identical(cfg, hf_cfg, dtype):
    ours = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).cuda()
    theirs = hf.Qwen3RotaryEmbedding(hf_cfg).cuda()
    # Small positions, a long prompt, and positions near the 40960 limit.
    pos = torch.cat([torch.arange(0, 1100), torch.arange(40900, 40960)]).cuda()
    T, Hq, Hk, D = len(pos), cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    q, k = _x(T, Hq, D, dtype=dtype, seed=1), _x(T, Hk, D, dtype=dtype, seed=2)

    cos, sin = ours(pos, dtype)
    hcos, hsin = theirs(q, pos[None])  # HF: [1, T, D]
    assert cos.dtype == dtype
    assert torch.equal(cos, hcos[0]) and torch.equal(sin, hsin[0])

    qo, ko = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    # HF layout is [B, H, T, D]; ours is [T, H, D].
    hq, hk = hf.apply_rotary_pos_emb(q.transpose(0, 1)[None], k.transpose(0, 1)[None], hcos, hsin)
    assert torch.equal(qo, hq[0].transpose(0, 1))
    assert torch.equal(ko, hk[0].transpose(0, 1))


@pytest.mark.parametrize("dtype", DTYPES)
def test_rope_position_zero_is_identity(cfg, dtype):
    # Pitfall 4: the first token has position 0 -> angle 0 -> cos 1, sin 0 -> unchanged.
    rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta).cuda()
    cos, sin = rope(torch.zeros(1, dtype=torch.long, device="cuda"), dtype)
    assert torch.all(cos == 1) and torch.all(sin == 0)
    q = _x(1, cfg.num_attention_heads, cfg.head_dim, dtype=dtype)
    assert torch.equal(apply_rope(q, cos, sin), q)


def test_rope_neox_pairing(cfg):
    # Pitfall 3: dimension j rotates together with j + head_dim/2, not with j + 1.
    D = cfg.head_dim
    rope = RotaryEmbedding(D, cfg.rope_theta).cuda()
    cos, sin = rope(torch.tensor([5], device="cuda"), torch.float32)
    x = torch.zeros(1, 1, D, device="cuda")
    x[..., 3] = 1.0
    y = apply_rope(x, cos, sin)[0, 0]
    nonzero = set(torch.nonzero(y).flatten().tolist())
    assert nonzero == {3, 3 + D // 2}
    # Rotations keep the length of every pair.
    assert math.isclose(y.norm().item(), 1.0, rel_tol=1e-6)


def test_rope_depends_only_on_relative_position(cfg):
    """q_m . k_n is the same for (m, n) = (10, 3) and (1010, 1003): distance 7 in both."""
    D = cfg.head_dim
    rope = RotaryEmbedding(D, cfg.rope_theta).cuda()
    q, k = _x(1, 1, D, dtype=torch.float64, seed=3), _x(1, 1, D, dtype=torch.float64, seed=4)

    def score(m, n):
        cm, sm = rope(torch.tensor([m], device="cuda"), torch.float64)
        cn, sn = rope(torch.tensor([n], device="cuda"), torch.float64)
        return (apply_rope(q, cm, sm) * apply_rope(k, cn, sn)).sum().item()

    # fp32 angles (as in HF) limit the precision to ~1e-4 relative at position ~1000.
    assert math.isclose(score(10, 3), score(1010, 1003), rel_tol=1e-3)
    assert not math.isclose(score(10, 3), score(10, 4), rel_tol=1e-3)


# ---------------- MLP, embedding, LM head (pitfall 11) ----------------

@pytest.mark.parametrize("dtype", DTYPES)
def test_mlp_bit_identical(cfg, hf_cfg, dtype):
    ours = SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size).to("cuda", dtype)
    theirs = hf.Qwen3MLP(hf_cfg).to("cuda", dtype)
    with torch.no_grad():
        for p in ("gate_proj", "up_proj", "down_proj"):
            w = _weight(f"model.layers.0.mlp.{p}.weight").to(dtype)
            assert getattr(ours, p).weight.shape == w.shape  # [out, in]
            getattr(ours, p).weight.copy_(w)
            getattr(theirs, p).weight.copy_(w)
        x = _x(37, cfg.hidden_size, dtype=dtype)
        assert torch.equal(ours(x), theirs(x))


def test_embedding_and_lm_head(cfg):
    w = _weight("model.embed_tokens.weight")
    emb = VocabEmbedding(cfg.vocab_size, cfg.hidden_size).to("cuda", torch.bfloat16)
    head = LMHead(cfg.vocab_size, cfg.hidden_size).to("cuda", torch.bfloat16)
    ref = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).to("cuda", torch.bfloat16)
    with torch.no_grad():
        emb.weight.copy_(w)
        head.weight.copy_(w)
        ref.weight.copy_(w)
        ids = torch.tensor([0, 151643, 151645, 42], device="cuda")
        assert torch.equal(emb(ids), w[ids])
        x = _x(5, cfg.hidden_size, dtype=torch.bfloat16)
        logits = head(x)
        assert logits.shape == (5, cfg.vocab_size)
        assert torch.equal(logits, ref(x))
