# inference-engines

LLM inference engines written from scratch for learning, one engine per model.
Shared rules: [CLAUDE.md](CLAUDE.md). Each engine has its own `CLAUDE.md` with its roadmap.

Hardware: NVIDIA RTX 5070 Laptop (Blackwell, sm_120, 8 GB VRAM), Ubuntu Linux.

## Engines

| Engine | Model | Attention | Status |
|---|---|---|---|
| [qwen3-1.7b](qwen3-1.7b/) | Qwen3-1.7B (dev: Qwen3-0.6B) | Softmax attention with GQA | Phase 1 done: own PyTorch model bit-identical to HF (fp32 + bf16), 50-token greedy match; cache-less loop 61.9 tok/s at ctx 1 (ceiling 107.6) |
