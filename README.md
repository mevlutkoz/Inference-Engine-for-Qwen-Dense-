# inference-engines

LLM inference engines written from scratch for learning, one engine per model.
Shared rules: [CLAUDE.md](CLAUDE.md). Each engine has its own `CLAUDE.md` with its roadmap.

Hardware: NVIDIA RTX 5070 Laptop (Blackwell, sm_120, 8 GB VRAM), Ubuntu Linux.

## Engines

| Engine | Model | Attention | Status |
|---|---|---|---|
| [qwen3-1.7b](qwen3-1.7b/) | Qwen3-1.7B (dev: Qwen3-0.6B) | Softmax attention with GQA | **Complete (phases 0-7).** Phase 7: speculative decoding (n-gram, Qwen3-0.6B draft, EAGLE-3) with verification on the decode CUDA graph and an exact rejection sampler; bs=1 decode 99.7 → 131.1 tok/s on chat (EAGLE-3, 1.31x) and 99.2 → 175.6 tok/s on code edits (1.77x); greedy output token-identical to the non-speculative engine. Demo: `uv run python scripts/demo_phase7.py`. Phase 6: quantization. Qwen3-4B-Instruct-2507 (8 GB in bf16) runs in 8 GB: FP8 (official, block-wise) 73.6 tok/s = 87.9% of ceiling, NVFP4 (own ModelOpt-format quantizer, activation-weighted scale search) 101.4 tok/s; NVFP4 + FP8 KV cache 2,680 tok/s at 64 requests. Quality vs bf16: FP8 PPL +0.5%, NVFP4 +6.7% (GSM8K 94.0% / 92.0%). Demo: `uv run python scripts/demo_phase6.py`. Phase 5: OpenAI-compatible server (`scripts/serve.py`), API process + GPU engine core process over ZeroMQ/msgspec, SSE streaming, cancellation on disconnect, Qwen3 thinking (`reasoning` field) and grammar-enforced tool calling (176/176 valid at T=1.0), Prometheus `/metrics`; the API layer costs +0.6% TPOT / +0.85 ms TTFT at 1 request and keeps 99.8% of the throughput at 64. Demo: `uv run python scripts/serve.py` + `uv run python scripts/demo_phase5.py`. Phase 4: per-request sampling (temperature, top-k/p, min-p, seeds, penalties, min_tokens), logprobs, streaming detokenization with stop strings, JSON schema/regex/EBNF via XGrammar (210/210 valid at T=1.0); Qwen3 sampling costs +0.7% (bs=1) / +2.6% (B=64) of a decode step. Demo: `uv run python scripts/demo_phase4.py`. Phase 3: paged KV cache, continuous batching with chunked prefill and preemption, prefix caching (TTFT 7.2x lower), decode CUDA graphs for batches; 64 concurrent requests 1782 tok/s = 18.3x one request, decode steps at 89-94% of the bandwidth ceiling; opt-in bit-exact batch-invariant mode (own Triton GEMM + attention). Phase 2: bs=1 100.6 tok/s = 93.8% of ceiling. Demo: `uv run python scripts/demo_phase3.py` |
