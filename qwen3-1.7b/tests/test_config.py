"""Config reader tests (pitfalls 1 and 9)."""

import json

import pytest

from qengine.config import Qwen3Config, UnsupportedConfigError

MODELS = ["models/Qwen3-0.6B", "models/Qwen3-1.7B"]


def _raw(model_dir):
    with open(f"{model_dir}/config.json") as f:
        return json.load(f)


@pytest.mark.parametrize("model_dir", MODELS)
def test_values_come_from_config(model_dir):
    raw = _raw(model_dir)
    cfg = Qwen3Config.from_model_dir(model_dir)
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "head_dim", "intermediate_size", "vocab_size", "tie_word_embeddings"):
        assert getattr(cfg, key) == raw[key], key
    assert cfg.rope_theta == float(raw["rope_theta"])
    assert cfg.rms_norm_eps == float(raw["rms_norm_eps"])


def test_head_dim_is_not_hidden_over_heads_on_0_6b():
    # Pitfall 1: this is the case that a hidden_size // num_heads formula gets wrong.
    cfg = Qwen3Config.from_model_dir("models/Qwen3-0.6B")
    assert cfg.hidden_size // cfg.num_attention_heads == 64
    assert cfg.head_dim == 128
    assert cfg.q_size == 2048 and cfg.q_size != cfg.hidden_size
    assert cfg.kv_size == 1024
    assert cfg.num_kv_groups == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("attention_bias", True),            # pitfall 9
        ("model_type", "qwen2"),
        ("hidden_act", "gelu"),
        ("rope_scaling", {"type": "yarn", "factor": 4.0}),
        ("use_sliding_window", True),
    ],
)
def test_unsupported_features_raise(key, value):
    raw = _raw("models/Qwen3-1.7B")
    raw[key] = value
    with pytest.raises(UnsupportedConfigError):
        Qwen3Config.from_dict(raw)


def test_missing_head_dim_raises():
    raw = _raw("models/Qwen3-1.7B")
    del raw["head_dim"]
    with pytest.raises(UnsupportedConfigError):
        Qwen3Config.from_dict(raw)


def test_bad_gqa_ratio_raises():
    raw = _raw("models/Qwen3-1.7B")
    raw["num_key_value_heads"] = 5
    with pytest.raises(UnsupportedConfigError):
        Qwen3Config.from_dict(raw)
