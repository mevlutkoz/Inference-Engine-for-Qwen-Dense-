"""Phase 4 demo: control over generation.

    uv run python scripts/demo_phase4.py                    # default mode
    uv run python scripts/demo_phase4.py --batch-invariant  # the seed check is exact here

1. One prompt, four ways in ONE batch: greedy, Qwen3's recommended sampling (T 0.6, top-k 20,
   top-p 0.95), the same with a seed, and a hot setting (T 1.2, min-p 0.05). The seeded request
   is then run again alone. In batch-invariant mode: same seed -> same tokens, always. In the
   default mode the batch's bf16 numerics can tip a near-tie, so the text may differ.
2. Penalties: a prompt that invites repetition, without and with presence/repetition penalty.
3. Streaming with a stop string: a Turkish answer printed chunk by chunk as the engine steps,
   cut at the first blank line ("\\n\\n"); no chunk ever holds a half character.
4. Logprobs: the first tokens of an answer with the model's own probability and the top-3
   alternatives.
5. Structured output: 6 requests at temperature 1.0 under a JSON schema (pydantic) and a regex,
   all validated.

Plug the laptop in first (on battery the GPU clocks down).
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")
ENGINE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_DIR))
from qengine.config import EngineConfig  # noqa: E402
from qengine.engine.llm_engine import LLMEngine  # noqa: E402
from qengine.model.qwen3 import build_model  # noqa: E402
from qengine.sampling import SamplingParams  # noqa: E402
from qengine.tokenizer import Qwen3Tokenizer  # noqa: E402


class City(BaseModel):
    name: str = Field(max_length=40)
    country: str = Field(max_length=40)
    population_millions: float = Field(ge=0, le=50)
    famous_for: list[str] = Field(max_length=3)
    climate: Literal["hot", "temperate", "cold"]


def one_line(s: str, n: int = 110) -> str:
    s = s.replace("\n", " ⏎ ")
    return s if len(s) <= n else s[:n] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-invariant", action="store_true")
    args = ap.parse_args()
    model_dir = ENGINE_DIR / "models/Qwen3-1.7B"
    tok = Qwen3Tokenizer(model_dir)
    chat = lambda t: tok.encode_chat([{"role": "user", "content": t}], enable_thinking=False)  # noqa: E731
    print("loading Qwen3-1.7B, sizing the KV pool, capturing decode graphs...", flush=True)
    model, _ = build_model(model_dir, "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=args.batch_invariant))
    eng = LLMEngine(model, tok.eos_token_ids, tokenizer=tok)
    eng.generate([chat("hi")], SamplingParams(max_new_tokens=4))  # warm-up

    # 1. four sampling settings in one batch, then the seed again alone
    p = chat("Bir deniz feneri bekçisi hakkında tek cümlelik bir hikâye yaz.")
    settings = {
        "greedy": SamplingParams(max_new_tokens=60),
        "qwen3 (T0.6 k20 p0.95)": SamplingParams(max_new_tokens=60, temperature=0.6, top_k=20, top_p=0.95),
        "qwen3 + seed=42": SamplingParams(max_new_tokens=60, temperature=0.6, top_k=20, top_p=0.95, seed=42),
        "hot (T1.2 min_p 0.05)": SamplingParams(max_new_tokens=60, temperature=1.2, min_p=0.05),
    }
    print("\n== 1. one prompt, four sampling settings in the same batch")
    reqs = eng.generate([p] * len(settings), list(settings.values()))
    for name, r in zip(settings, reqs):
        print(f"  {name:24s} {one_line(r.text)}")
    again = eng.generate([p], settings["qwen3 + seed=42"])[0]
    same = again.output_ids == reqs[2].output_ids
    print(f"  seed=42 again, alone:    {'identical' if same else 'DIFFERENT'} "
          f"({'same seed, same tokens' if same else 'default mode: bf16 batch numerics tipped a near-tie; run with --batch-invariant'})")

    # 2. penalties
    p = chat("List as many fruits as you can, comma separated.")
    print("\n== 2. penalties (greedy, 80 tokens)")
    for name, sp in [("no penalty", SamplingParams(max_new_tokens=80)),
                     ("presence 1.5 + repetition 1.1", SamplingParams(max_new_tokens=80, presence_penalty=1.5,
                                                                       repetition_penalty=1.1))]:
        r = eng.generate([p], sp)[0]
        words = [w.strip().lower() for w in r.text.split(",") if w.strip()]
        print(f"  {name:30s} {len(words)} items, {len(set(words))} distinct: {one_line(r.text, 90)}")

    # 3. streaming with a stop string
    print("\n== 3. streaming, stop at the first blank line (\\n\\n); chunks separated by |")
    r = eng.add_request(chat("İstanbul'u üç paragrafta anlat: tarih, kültür ve yemek."),
                        SamplingParams(max_new_tokens=200, stop=["\n\n"]))
    print("  ", end="")
    t0 = time.perf_counter()
    while eng.has_unfinished():
        eng.step()
        chunk = r.detok.next_chunk(finished=r.finish_reason is not None)
        if chunk:
            print(chunk.replace("\n", "⏎") + "|", end="", flush=True)
    print(f"\n  finish_reason={r.finish_reason!r} stop_reason={r.stop_reason!r}, {len(r.output_ids)} tokens "
          f"in {time.perf_counter() - t0:.2f} s; text never contains the stop string: {'\n\n' not in r.text}")

    # 4. logprobs
    print("\n== 4. logprobs (raw: the model's own probabilities), first 6 tokens")
    r = eng.generate([chat("What is the capital of Australia? One word.")],
                     SamplingParams(max_new_tokens=6, logprobs=3))[0]
    for e in r.logprobs:
        alts = ", ".join(f"{tok.decode([t])!r} {math.exp(lp):.1%}" for t, lp in e.top)
        print(f"  {tok.decode([e.token_id])!r:14s} p={math.exp(e.logprob):6.1%} rank {e.rank}   top-3: {alts}")

    # 5. structured output
    print("\n== 5. structured output at temperature 1.0")
    schema = City.model_json_schema()
    rx = r"([01]\d|2[0-3]):[0-5]\d"  # a real 24-hour time
    jobs = [("json", chat(f"Describe {c} as JSON."), SamplingParams(max_new_tokens=200, temperature=1.0,
                                                                    json_schema=schema))
            for c in ("İzmir", "Tokyo", "Reykjavik", "Cairo")]
    jobs += [("regex", chat(f"What time does a typical {m} start? Answer HH:MM."),
              SamplingParams(max_new_tokens=10, temperature=1.0, regex=rx)) for m in ("school day", "football match")]
    reqs = eng.generate([j[1] for j in jobs], [j[2] for j in jobs])
    ok = 0
    for (kind, _, _), r in zip(jobs, reqs):
        valid = (City.model_validate_json(r.text) is not None) if kind == "json" else bool(re.fullmatch(rx, r.text))
        ok += valid
        print(f"  [{'valid' if valid else 'INVALID'}] {one_line(r.text, 120)}")
    print(f"  {ok}/{len(jobs)} valid")
    assert eng.cache.pool.num_free == eng.cache.pool.num_blocks, "KV blocks leaked"
    print("\nevery KV block is back in the pool")


if __name__ == "__main__":
    main()
