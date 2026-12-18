"""Phase 3 demo: many requests at once on the paged-KV engine.

    uv run python scripts/demo_phase3.py                    # default mode
    uv run python scripts/demo_phase3.py --batch-invariant  # bit-identical to running alone

1. Eight different questions are sent together; the scheduler batches them (chunked prefill,
   continuous batching, decode CUDA graphs). Prints each answer's start, its TTFT, and the
   throughput of the batch vs one request alone.
2. Prefix caching: four questions about the same ~1000-token document. The first request
   computes the document's K/V; the next three find it in the cache.
3. Each question is run again ALONE and compared token by token with its batched answer.
   Default mode: identical, or a divergence at a near-tie (two candidate tokens with almost the
   same score, where the batch's different rounding can tip the choice); the demo prints both
   candidates and their score gap in both runs. (The "alone" runs also hit the prefix cache of
   the batched runs, so their last prefill chunk has a different GEMM shape too.)
   --batch-invariant: identical by construction.

Plug the laptop in first (on battery the GPU clocks down).
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore", message=r".*TRITON_DEFAULT_FP_FUSION.*")
ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR))
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.llm_engine import LLMEngine  # noqa: E402
from qengine.engine.request import RequestStatus, SamplingParams  # noqa: E402
from qengine.model.compare import first_divergence  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402

QUESTIONS = [
    "Türkiye'nin başkenti neresidir? Kısaca açıkla.",
    "What is a KV cache in LLM inference? Two sentences.",
    "Write a haiku about GPUs.",
    "Explain rotary position embeddings in two sentences.",
    "What is 17 * 23? Show the steps.",
    "List three prime numbers greater than 100.",
    "İstanbul Boğazı neden önemlidir? İki cümleyle anlat.",
    "Why is LLM decoding memory-bound? Answer briefly.",
]


def timed_generate(eng, prompts, params):
    """Run prompts together; returns requests and each one's TTFT (ms)."""
    t0 = time.perf_counter()
    reqs = [eng.add_request(p, params) for p in prompts]
    ttft = {}
    while eng.has_unfinished():
        eng.step()
        now = time.perf_counter()
        for r in reqs:
            if r.output_ids and r.request_id not in ttft:
                ttft[r.request_id] = (now - t0) * 1e3
    wall = time.perf_counter() - t0
    return reqs, [ttft[r.request_id] for r in reqs], wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-invariant", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()
    model_dir = ENGINE_DIR / "models/Qwen3-1.7B"
    tok = Qwen3Tokenizer(model_dir)
    chat = lambda t: tok.encode_chat([{"role": "user", "content": t}], enable_thinking=False)  # noqa: E731
    mode = "batch-invariant" if args.batch_invariant else "default"
    print(f"loading Qwen3-1.7B ({mode} mode), sizing the KV pool, capturing decode graphs...", flush=True)
    model, _ = build_model(model_dir, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=args.batch_invariant))
    eng = LLMEngine(model, tok.eos_token_ids)
    m = eng.memory
    print(f"KV pool: {eng.cache.pool.num_blocks} blocks x 16 = {eng.cache.pool.num_blocks * 16} token positions "
          f"({eng.cache.pool.num_blocks * m['bytes_per_block'] / 2**30:.2f} GiB; graphs hold {m['reserve'] / 2**20:.0f} MiB)\n")
    params = SamplingParams(max_new_tokens=args.max_new_tokens, keep_logits=True)

    # 1. eight questions together
    prompts = [chat(q) for q in QUESTIONS]
    eng.generate(prompts[:2], SamplingParams(max_new_tokens=4))  # warm-up
    reqs, ttft, wall = timed_generate(eng, prompts, params)
    ntok = sum(len(r.output_ids) for r in reqs)
    print(f"== 1. {len(prompts)} questions together: {ntok} tokens in {wall:.2f} s = {ntok / wall:.0f} tok/s")
    for q, r, t in zip(QUESTIONS, reqs, ttft):
        ans = tok.decode(r.output_ids).replace("\n", " ")
        print(f"  [{t:5.0f} ms TTFT, {len(r.output_ids):3d} tok] {q[:44]:44s} -> {ans[:70]}...")
    alone_req, _, alone_wall = timed_generate(eng, prompts[:1], params)
    n1 = len(alone_req[0].output_ids)
    print(f"  one request alone: {n1} tokens in {alone_wall:.2f} s = {n1 / alone_wall:.0f} tok/s "
          f"-> batching gave {ntok / wall / (n1 / alone_wall):.1f}x\n")

    # 2. shared document, prefix cache
    doc = tok.decode(tok.encode((ENGINE_DIR.parent / "CLAUDE.md").read_text())[:1000])
    asks = ["What language must code comments be in?", "What is the GPU?", "How are benchmarks measured?",
            "What happens at the end of a phase?"]
    hits0 = eng.scheduler.prefix_hit_tokens
    print(f"== 2. prefix caching: 4 questions about the same {len(tok.encode(doc))}-token document")
    for i, a in enumerate(asks):
        p = chat(doc + "\n\n" + a + " Answer in one sentence.")
        before = eng.scheduler.prefix_hit_tokens
        (r,), (t,), _ = timed_generate(eng, [p], SamplingParams(max_new_tokens=40))
        got = eng.scheduler.prefix_hit_tokens - before
        print(f"  {a:42s} TTFT {t:6.1f} ms, {got:4d}/{len(p)} prompt tokens from the cache -> "
              f"{tok.decode(r.output_ids).strip()[:60]}")
    print(f"  (the first request computed the document; {eng.scheduler.prefix_hit_tokens - hits0} tokens were reused)\n")

    # 3. batched answers vs alone
    print("== 3. each question alone vs in the batch of 8")
    same = 0
    for q, p, r in zip(QUESTIONS, prompts, reqs):
        (a,), _, _ = timed_generate(eng, [p], params)
        f = first_divergence(r.output_ids, a.output_ids)
        if f is None:
            same += 1
            print(f"  identical ({len(a.output_ids)} tokens): {q[:50]}")
        else:
            # the evidence: at the first different token, the two best candidates and their
            # score gap in both runs; a near-tie is a gap of the size of bf16 rounding noise
            def top2(req):
                v, i = req.step_logits[f].topk(2)
                return f"{tok.decode([int(i[0])])!r} {v[0]:.3f} vs {tok.decode([int(i[1])])!r} {v[1]:.3f} " \
                       f"(gap {v[0] - v[1]:.3f})"
            print(f"  differs from token {f}: {q[:50]}\n      batch: {top2(r)}\n      alone: {top2(a)}")
    print(f"  {same}/{len(prompts)} identical" + ("  (batch-invariant: must be 8/8)" if args.batch_invariant else ""))
    assert all(r.status == RequestStatus.FINISHED for r in reqs)
    assert eng.cache.pool.num_free == eng.cache.pool.num_blocks, "KV blocks leaked"
    print("  every KV block is back in the pool")


if __name__ == "__main__":
    main()
