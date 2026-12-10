"""Phase 0: sanity checks for the decode-ceiling byte accounting (benchmarks/ceiling.py)."""

import json
import sys
from pathlib import Path

import pytest

ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR / "benchmarks"))
from ceiling import bytes_per_decode_token  # noqa: E402


@pytest.mark.parametrize("name", ["Qwen3-0.6B", "Qwen3-1.7B"])
def test_byte_accounting(name):
    d = ENGINE_DIR / "models" / name
    if not (d / "config.json").exists():
        pytest.skip("model not downloaded")
    cfg = json.loads((d / "config.json").read_text())
    b = bytes_per_decode_token(d)

    # Independent formula for the KV cache: layers x kv_heads x head_dim x (K,V) x bf16.
    assert b["kv_per_context_token"] == (cfg["num_hidden_layers"] * cfg["num_key_value_heads"]
                                         * cfg["head_dim"] * 2 * 2)
    # Tied model: the LM head IS the embedding matrix [vocab, hidden] in bf16.
    assert b["lm_head"] == cfg["vocab_size"] * cfg["hidden_size"] * 2
    # Files hold embed + lm_head copies; per token we read the matrix once + one embedding row.
    assert b["weights_per_token"] == b["file_bytes"] - b["lm_head"] + b["embed_row"]
