"""Phase 0: the model weights are downloaded, complete, readable, and invisible to git."""

import json
import subprocess
from pathlib import Path

import pytest
from safetensors import safe_open

ENGINE_DIR = Path(__file__).resolve().parents[1]
MODELS = ["Qwen3-0.6B", "Qwen3-1.7B"]


def _model_dir(name: str) -> Path:
    d = ENGINE_DIR / "models" / name
    if not (d / "config.json").exists():
        pytest.skip(f"{name} not downloaded: run `bash scripts/download_models.sh`")
    return d


@pytest.mark.parametrize("name", MODELS)
def test_config_is_qwen3(name):
    cfg = json.loads((_model_dir(name) / "config.json").read_text())
    assert cfg["model_type"] == "qwen3"


@pytest.mark.parametrize("name", MODELS)
def test_safetensors_headers_are_readable(name):
    """Open every shard's header (no weights are loaded) and check the tensor count.

    A truncated download breaks the header or the index, so this catches partial files.
    """
    d = _model_dir(name)
    shards = sorted(d.glob("*.safetensors"))
    assert shards, "no .safetensors files"
    names = set()
    for shard in shards:
        with safe_open(shard, framework="pt") as f:
            names.update(f.keys())
    index = d / "model.safetensors.index.json"
    if index.exists():  # multi-shard models list every tensor in the index
        assert names == set(json.loads(index.read_text())["weight_map"])
    assert any(n.endswith("embed_tokens.weight") for n in names)


@pytest.mark.parametrize("name", MODELS)
def test_weights_are_git_ignored(name):
    shard = next(_model_dir(name).glob("*.safetensors"))
    # `git check-ignore` exits with 0 when the path IS ignored.
    r = subprocess.run(["git", "check-ignore", "-q", str(shard)], cwd=ENGINE_DIR)
    assert r.returncode == 0, f"{shard} is NOT ignored by git"
