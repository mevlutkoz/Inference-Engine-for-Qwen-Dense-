"""Start the OpenAI-compatible server (phase 5).

    uv run python scripts/serve.py --model models/Qwen3-1.7B --port 8000

Then any OpenAI client works against it, for example:

    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    r = client.chat.completions.create(model="Qwen3-1.7B",
                                       messages=[{"role": "user", "content": "Merhaba!"}])
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import uvicorn  # noqa: E402

from qengine.engine.async_llm import AsyncLLM  # noqa: E402
from qengine.engine.core_messages import EngineArgs  # noqa: E402
from qengine.server.api_server import build_app, load_generation_defaults  # noqa: E402
from qengine.server.reasoning import template_has_reasoning  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/Qwen3-1.7B")
    ap.add_argument("--served-model-name", default=None, help="default: the model folder's name")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="default: the model's limit, lowered to what the KV pool holds")
    ap.add_argument("--num-blocks", type=int, default=None, help="KV blocks; default: sized by profiling")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--max-batched-tokens", type=int, default=2048)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--batch-invariant", action="store_true", help="bit-identical results in any batch (slower)")
    ap.add_argument("--kv-cache-dtype", choices=["auto", "fp8", "fp8_e4m3"], default="auto",
                    help="auto: K/V in the model dtype; fp8: E4M3, half the bytes per token (phase 6)")
    ap.add_argument("--generation-config", choices=["auto", "none"], default="auto",
                    help="auto: sampling defaults from the model's generation_config.json")
    ap.add_argument("--reasoning-parser", choices=["auto", "qwen3", "none"], default="auto",
                    help="qwen3: <think>...</think> goes to the reasoning field; none: left in content; "
                         "auto: qwen3 if the model's chat template has think blocks, else none")
    ap.add_argument("--log-level", default="warning")
    a = ap.parse_args(argv)

    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    args = EngineArgs(model=a.model, num_blocks=a.num_blocks, max_batched_tokens=a.max_batched_tokens,
                      max_num_seqs=a.max_num_seqs, max_model_len=a.max_model_len,
                      gpu_memory_utilization=a.gpu_memory_utilization,
                      enable_prefix_caching=not a.no_prefix_caching, cuda_graph=not a.no_cuda_graph,
                      batch_invariant=a.batch_invariant, kv_cache_dtype=a.kv_cache_dtype)
    name = a.served_model_name or os.path.basename(os.path.normpath(a.model))
    defaults = load_generation_defaults(a.model) if a.generation_config == "auto" else {}
    parser = a.reasoning_parser
    if parser == "auto":
        template = json.loads((Path(a.model) / "tokenizer_config.json").read_text()).get("chat_template", "")
        parser = "qwen3" if template_has_reasoning(template) else "none"
    app = build_app(AsyncLLM(args), name, defaults, reasoning_parser=parser == "qwen3")
    # uvloop: libuv-based event loop (what vLLM runs on). The HTTP parser is h11 (pure Python);
    # httptools would be faster but is another dependency, measured in sub-step 6 first.
    uvicorn.run(app, host=a.host, port=a.port, loop="uvloop", log_level=a.log_level, access_log=False,
                timeout_graceful_shutdown=10)


if __name__ == "__main__":
    main()
