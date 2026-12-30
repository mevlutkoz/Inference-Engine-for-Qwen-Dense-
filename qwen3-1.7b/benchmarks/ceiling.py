"""Batch-size-1 decode ceiling: how many tokens/s the memory bandwidth allows at most.

Idea: to generate ONE token, the GPU must read every weight once (plus the KV cache of
all previous tokens). Reading is the bottleneck, so
    ceiling tokens/s = measured read bandwidth / bytes read per token.

Nothing here is hardcoded: shapes come from the safetensors headers, sizes from config.json.

Usage (from qwen3-1.7b/):
    uv run python benchmarks/ceiling.py --bandwidth-json benchmarks/results/bandwidth_balanced.json
"""

import argparse
import json
from pathlib import Path

from safetensors import safe_open

ENGINE_DIR = Path(__file__).resolve().parents[1]
BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}  # U8: NVFP4 packs two 4-bit codes per byte


def tensor_bytes(model_dir: Path) -> dict[str, int]:
    """name -> size in bytes, read from the safetensors headers only (no weights loaded)."""
    out = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():
                sl = f.get_slice(name)
                n = 1
                for d in sl.get_shape():
                    n *= d
                out[name] = n * BYTES[sl.get_dtype()]
    return out


def bytes_per_decode_token(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text())
    tb = tensor_bytes(model_dir)
    dtype_bytes = BYTES["BF16"] if cfg.get("torch_dtype", "bfloat16") == "bfloat16" else 4

    embed = tb["model.embed_tokens.weight"]
    # The embedding is a lookup table: one token reads ONE row (hidden_size numbers), not the matrix.
    embed_row = cfg["hidden_size"] * dtype_bytes
    # The LM head multiplies by the whole [vocab, hidden] matrix: read in full every token.
    # With tie_word_embeddings it is the same matrix as the embedding, read once here.
    lm_head = embed if cfg["tie_word_embeddings"] else tb["lm_head.weight"]
    layers_and_norms = sum(b for n, b in tb.items()
                           if n not in ("model.embed_tokens.weight", "lm_head.weight"))

    # KV cache bytes per token of context, read again at every decode step.
    kv_per_token = (cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["head_dim"]
                    * 2 * dtype_bytes)  # x2: one K and one V
    return {
        "file_bytes": sum(tb.values()),
        "layers_and_norms": layers_and_norms,
        "lm_head": lm_head,
        "embed_row": embed_row,
        "weights_per_token": layers_and_norms + lm_head + embed_row,
        "kv_per_context_token": kv_per_token,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bandwidth-json", type=Path,
                    default=ENGINE_DIR / "benchmarks/results/bandwidth_balanced.json")
    ap.add_argument("--models", nargs="+", default=["Qwen3-0.6B", "Qwen3-1.7B"])
    ap.add_argument("--contexts", nargs="+", type=int, default=[0, 1024, 4096])
    args = ap.parse_args()

    bw = json.loads(args.bandwidth_json.read_text())["roofline_read_gbs"] * 1e9
    print(f"measured read bandwidth: {bw / 1e9:.1f} GB/s ({args.bandwidth_json.name})\n")

    for m in args.models:
        b = bytes_per_decode_token(ENGINE_DIR / "models" / m)
        print(f"== {m}")
        print(f"  files on disk          {b['file_bytes'] / 1e9:6.3f} GB  (lm_head stored as a 2nd copy)")
        print(f"  layers + norms         {b['layers_and_norms'] / 1e9:6.3f} GB")
        print(f"  lm_head (tied embed)   {b['lm_head'] / 1e9:6.3f} GB")
        print(f"  embedding: 1 row       {b['embed_row'] / 1e3:6.1f} KB")
        print(f"  = weights read/token   {b['weights_per_token'] / 1e9:6.3f} GB")
        print(f"  KV cache per context token: {b['kv_per_context_token'] / 1024:.0f} KiB")
        for ctx in args.contexts:
            total = b["weights_per_token"] + ctx * b["kv_per_context_token"]
            tps = bw / total
            print(f"  context {ctx:5d}: {total / 1e9:6.3f} GB/token -> ceiling {tps:6.1f} tok/s "
                  f"({1e3 / tps:5.2f} ms/token)")
        print()


if __name__ == "__main__":
    main()
