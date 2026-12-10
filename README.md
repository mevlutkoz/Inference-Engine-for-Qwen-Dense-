# inference-engines

LLM inference engines written from scratch for learning, one engine per model.
Shared rules: [CLAUDE.md](CLAUDE.md). Each engine has its own `CLAUDE.md` with its roadmap.

Hardware: NVIDIA RTX 5070 Laptop (Blackwell, sm_120, 8 GB VRAM), Ubuntu Linux.

## Engines

| Engine | Model | Attention | Status |
|---|---|---|---|
| [qwen3-1.7b](qwen3-1.7b/) | Qwen3-1.7B (dev: Qwen3-0.6B) | Softmax attention with GQA | Phase 0 done: 370 GB/s roofline, ceiling 107.6 tok/s, HF baseline 69.3 / 91.9 tok/s (default / compiled) |
