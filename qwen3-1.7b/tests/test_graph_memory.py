"""Phase 6 regression: capturing CUDA graphs must not leak device memory.

FlashInfer keeps one scratch workspace per CUDA stream for some GEMMs (40 MiB each for the FP8
groupwise GEMM, held in a process-wide dict and never freed). Capturing every batch size on a
fresh side stream therefore left 9 x 40 MiB behind per capture round (measured on Qwen3-4B FP8:
the KV pool shrank from ~10k to 1.8k tokens). All captures now share one stream per device
(qengine.engine.cuda_graph.capture_stream), so a second round allocates nothing new."""

import gc
from pathlib import Path

import pytest
import torch

import qengine  # noqa: F401

FP8_DIR = Path(__file__).resolve().parents[1] / "models" / "Qwen3-1.7B-FP8"

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU"),
    pytest.mark.skipif(not (FP8_DIR / "model.safetensors").exists(), reason="Qwen3-1.7B-FP8 not downloaded"),
]


@torch.no_grad()
def test_repeated_graph_capture_does_not_grow_device_memory():
    from qengine.cache.paged_kv_cache import PagedKVCache
    from qengine.config import EngineConfig
    from qengine.engine.model_runner import ModelRunner
    from qengine.model.qwen3 import build_model

    model, _ = build_model(FP8_DIR, "cuda", torch.bfloat16, engine=EngineConfig())
    model.model.rotary_emb.precompute(4096, torch.bfloat16)

    def capture_round() -> int:
        cache = PagedKVCache(model.cfg, 4, "cuda", torch.bfloat16)
        runner = ModelRunner(model, cache, 256, 4096, cuda_graph=True)
        runner.capture_all(64)
        del runner, cache
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return torch.cuda.memory_allocated()

    first = capture_round()      # first round may create lasting scratch (one per stream used)
    second = capture_round()
    third = capture_round()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\nallocated after rounds: {first / 2**20:.0f} / {second / 2**20:.0f} / {third / 2**20:.0f} MiB")
    assert second == first and third == first
