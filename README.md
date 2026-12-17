# inference-engines

LLM inference engines written from scratch for learning, one engine per model.
Shared rules: [CLAUDE.md](CLAUDE.md). Each engine has its own `CLAUDE.md` with its roadmap.

Hardware: NVIDIA RTX 5070 Laptop (Blackwell, sm_120, 8 GB VRAM), Ubuntu Linux.

## Engines

| Engine | Model | Attention | Status |
|---|---|---|---|
| [qwen3-1.7b](qwen3-1.7b/) | Qwen3-1.7B (dev: Qwen3-0.6B) | Softmax attention with GQA | Phase 2 done: bs=1 decode 100.6 tok/s = 93.8% of the 107.3 tok/s bandwidth ceiling (HF eager 69.3, HF + torch.compile 91.9); KV cache, fused weights, FlashInfer attention, own Triton kernels, CUDA graph decode. Demo: `uv run python scripts/demo_phase2.py` |
