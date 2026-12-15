"""Strict loader tests (pitfalls 13, 14, 15) on small synthetic checkpoints, plus name/shape
checks on the real checkpoints."""

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from qengine.config import Qwen3Config
from qengine.model.loader import WeightLoadError, checkpoint_files, load_weights

V, H = 32, 8  # tiny vocab and hidden size


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(V, H)
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.empty(H))


class TinyLM(nn.Module):
    """Same parameter names as the real checkpoint's embedding/norm/lm_head."""

    def __init__(self, tied: bool):
        super().__init__()
        self.model = _Inner()
        self.lm_head = nn.Linear(H, V, bias=False)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight


def _tensors(seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return {
        "model.embed_tokens.weight": torch.randn(V, H, generator=g).to(dtype),
        "model.norm.weight": torch.randn(H, generator=g).to(dtype),
    }


def _save(tmp_path, tensors):
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(tmp_path / "model.safetensors"))
    return tmp_path


def _model(tied, dtype=torch.bfloat16, device="cuda"):
    m = TinyLM(tied).to(device=device, dtype=dtype)
    # Fill with NaN so any parameter the loader forgets is obvious.
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(float("nan"))
    return m


def test_tied_loads_and_shares_storage(tmp_path):
    t = _tensors()
    t["lm_head.weight"] = t["model.embed_tokens.weight"].clone()  # Qwen3 stores a copy
    m = _model(tied=True)
    rep = load_weights(m, _save(tmp_path, t), tie_word_embeddings=True)
    assert rep.tied_lm_head_checked
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    assert torch.equal(m.lm_head.weight.cpu(), t["lm_head.weight"])
    assert torch.equal(m.model.norm.weight.cpu(), t["model.norm.weight"])


def test_tied_without_lm_head_in_file(tmp_path):
    m = _model(tied=True)
    rep = load_weights(m, _save(tmp_path, _tensors()), tie_word_embeddings=True)
    assert not rep.tied_lm_head_checked
    assert not any(p.isnan().any() for p in m.parameters())


def test_tied_but_file_lm_head_differs_raises(tmp_path):
    t = _tensors()
    t["lm_head.weight"] = t["model.embed_tokens.weight"] + 1
    with pytest.raises(WeightLoadError, match="differs"):
        load_weights(_model(tied=True), _save(tmp_path, t), tie_word_embeddings=True)


def test_untied_lm_head_comes_from_file(tmp_path):
    t = _tensors()
    t["lm_head.weight"] = torch.randn(V, H).to(torch.bfloat16)
    m = _model(tied=False)
    load_weights(m, _save(tmp_path, t), tie_word_embeddings=False)
    assert m.lm_head.weight.data_ptr() != m.model.embed_tokens.weight.data_ptr()
    assert torch.equal(m.lm_head.weight.cpu(), t["lm_head.weight"])
    assert not torch.equal(m.lm_head.weight, m.model.embed_tokens.weight)


def test_untied_missing_lm_head_raises(tmp_path):
    with pytest.raises(WeightLoadError, match="missing"):
        load_weights(_model(tied=False), _save(tmp_path, _tensors()), tie_word_embeddings=False)


def test_config_model_tie_disagreement_raises(tmp_path):
    with pytest.raises(WeightLoadError, match="tie_word_embeddings"):
        load_weights(_model(tied=True), _save(tmp_path, _tensors()), tie_word_embeddings=False)


def test_missing_tensor_raises(tmp_path):
    t = _tensors()
    del t["model.norm.weight"]
    with pytest.raises(WeightLoadError, match="missing"):
        load_weights(_model(tied=True), _save(tmp_path, t), tie_word_embeddings=True)


def test_unexpected_tensor_raises(tmp_path):
    t = _tensors()
    t["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(4, dtype=torch.bfloat16)
    with pytest.raises(WeightLoadError, match="unexpected"):
        load_weights(_model(tied=True), _save(tmp_path, t), tie_word_embeddings=True)


def test_shape_mismatch_raises(tmp_path):
    t = _tensors()
    t["model.norm.weight"] = torch.zeros(H + 1, dtype=torch.bfloat16)
    with pytest.raises(WeightLoadError, match="shape"):
        load_weights(_model(tied=True), _save(tmp_path, t), tie_word_embeddings=True)


def test_persistent_buffer_raises(tmp_path):
    m = _model(tied=True)
    m.register_buffer("cos_table", torch.zeros(2, device="cuda"))  # persistent by default
    with pytest.raises(WeightLoadError, match="buffers"):
        load_weights(m, _save(tmp_path, _tensors()), tie_word_embeddings=True)


def test_bf16_stays_bf16(tmp_path):
    # Pitfall 15: a bf16 model gets bf16 params, bit-identical to the file.
    t = _tensors()
    m = _model(tied=True, dtype=torch.bfloat16)
    load_weights(m, _save(tmp_path, t), tie_word_embeddings=True)
    for p in m.parameters():
        assert p.dtype == torch.bfloat16
    assert torch.equal(m.model.embed_tokens.weight.cpu(), t["model.embed_tokens.weight"])


def test_fp32_model_upcasts_exactly(tmp_path):
    # fp32 test mode: bf16 file values must arrive exactly (bf16 -> fp32 is lossless).
    t = _tensors()
    m = _model(tied=True, dtype=torch.float32)
    load_weights(m, _save(tmp_path, t), tie_word_embeddings=True)
    assert m.model.embed_tokens.weight.dtype == torch.float32
    assert torch.equal(m.model.embed_tokens.weight.cpu(), t["model.embed_tokens.weight"].float())


# ---- real checkpoints: names and shapes match what config.json describes ----

def _expected_shapes(cfg: Qwen3Config) -> dict[str, tuple[int, ...]]:
    h, d = cfg.hidden_size, cfg.head_dim
    shapes = {
        "model.embed_tokens.weight": (cfg.vocab_size, h),
        "model.norm.weight": (h,),
        "lm_head.weight": (cfg.vocab_size, h),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        shapes |= {
            p + "input_layernorm.weight": (h,),
            p + "post_attention_layernorm.weight": (h,),
            # Linear weights are [out, in]: y = x @ W.T (pitfall 11).
            p + "self_attn.q_proj.weight": (cfg.q_size, h),
            p + "self_attn.k_proj.weight": (cfg.kv_size, h),
            p + "self_attn.v_proj.weight": (cfg.kv_size, h),
            p + "self_attn.o_proj.weight": (h, cfg.q_size),
            # QK-Norm weight is per head_dim, shared by all heads (pitfall 2).
            p + "self_attn.q_norm.weight": (d,),
            p + "self_attn.k_norm.weight": (d,),
            p + "mlp.gate_proj.weight": (cfg.intermediate_size, h),
            p + "mlp.up_proj.weight": (cfg.intermediate_size, h),
            p + "mlp.down_proj.weight": (h, cfg.intermediate_size),
        }
    return shapes


@pytest.mark.parametrize("model_dir", ["models/Qwen3-0.6B", "models/Qwen3-1.7B"])
def test_real_checkpoint_names_and_shapes(model_dir):
    cfg = Qwen3Config.from_model_dir(model_dir)
    files = checkpoint_files(model_dir)
    expected = _expected_shapes(cfg)
    assert set(files) == set(expected)
    for name, path in files.items():
        with safe_open(path, framework="pt") as f:
            sl = f.get_slice(name)
            assert tuple(sl.get_shape()) == expected[name], name
            assert sl.get_dtype() == "BF16", name


# ---- packed parameters (phase 2 fused qkv_proj / gate_up_proj) ----

class PackedLM(TinyLM):
    """Packs two checkpoint tensors into one parameter via checkpoint_map, like qkv_proj."""

    def __init__(self, offsets=(0, V)):
        super().__init__(tied=True)
        self.packed = nn.Parameter(torch.empty(2 * V, H))
        self.offsets = offsets

    def checkpoint_map(self):
        return {
            "model.embed_tokens.weight": ("model.embed_tokens.weight", 0),
            "model.norm.weight": ("model.norm.weight", 0),
            "a.weight": ("packed", self.offsets[0]),
            "b.weight": ("packed", self.offsets[1]),
        }


def _packed_tensors():
    t = _tensors()
    t["a.weight"] = torch.randn(V, H).to(torch.bfloat16)
    t["b.weight"] = torch.randn(V, H).to(torch.bfloat16)
    return t


def test_packed_rows_land_in_place(tmp_path):
    t = _packed_tensors()
    m = PackedLM().to("cuda", torch.bfloat16)
    load_weights(m, _save(tmp_path, t), tie_word_embeddings=True)
    assert torch.equal(m.packed.cpu(), torch.cat([t["a.weight"], t["b.weight"]]))


@pytest.mark.parametrize("offsets,match", [((0, V - 1), "overlap"), ((0, V + 1), "fit|not loaded"), ((1, V), "not loaded")])
def test_packed_gap_or_overlap_raises(tmp_path, offsets, match):
    with pytest.raises(WeightLoadError, match=match):
        load_weights(PackedLM(offsets).to("cuda", torch.bfloat16), _save(tmp_path, _packed_tensors()), True)


def test_real_fused_model_equals_checkpoint_concat():
    from qengine.config import EngineConfig
    from qengine.model.qwen3 import build_model

    model, _ = build_model("models/Qwen3-1.7B", "cuda", torch.bfloat16, engine=EngineConfig())
    files = checkpoint_files("models/Qwen3-1.7B")
    for layer in (0, 27):
        p = f"model.layers.{layer}."
        parts = {}
        for n in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
            full = p + ("self_attn." if n[0] in "qkv" else "mlp.") + n + ".weight"
            with safe_open(files[full], framework="pt") as f:
                parts[n] = f.get_tensor(full)
        attn = model.get_submodule(p + "self_attn")
        mlp = model.get_submodule(p + "mlp")
        assert torch.equal(attn.qkv_proj.weight.cpu(), torch.cat([parts["q_proj"], parts["k_proj"], parts["v_proj"]]))
        assert torch.equal(mlp.gate_up_proj.weight.cpu(), torch.cat([parts["gate_proj"], parts["up_proj"]]))
    del model
    torch.cuda.empty_cache()
