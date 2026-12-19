# inference-engines

LLM inference engines written from scratch for learning, one engine per model.
Shared rules: [CLAUDE.md](CLAUDE.md). Each engine has its own `CLAUDE.md` with its roadmap.

Hardware: NVIDIA RTX 5070 Laptop (Blackwell, sm_120, 8 GB VRAM), Ubuntu Linux.

## Engines

| Engine | Model | Attention | Status |
|---|---|---|---|
| [qwen3-1.7b](qwen3-1.7b/) | Qwen3-1.7B (dev: Qwen3-0.6B) | Softmax attention with GQA | Phase 4 done: per-request sampling (temperature, top-k/p, min-p, seeds, penalties, min_tokens), logprobs, streaming detokenization with stop strings, JSON schema/regex/EBNF via XGrammar (210/210 valid at T=1.0); Qwen3 sampling costs +0.7% (bs=1) / +2.6% (B=64) of a decode step. Demo: `uv run python scripts/demo_phase4.py`. Phase 3: paged KV cache, continuous batching with chunked prefill and preemption, prefix caching (TTFT 7.2x lower), decode CUDA graphs for batches; 64 concurrent requests 1782 tok/s = 18.3x one request, decode steps at 89-94% of the bandwidth ceiling; opt-in bit-exact batch-invariant mode (own Triton GEMM + attention). Phase 2: bs=1 100.6 tok/s = 93.8% of ceiling. Demo: `uv run python scripts/demo_phase3.py` |
