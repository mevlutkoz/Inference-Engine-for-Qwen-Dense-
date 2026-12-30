"""Quality of every format vs bf16 (phase 6, sub-step 6).

    uv run python benchmarks/quality_eval.py wikitext --ref Qwen3-1.7B --models Qwen3-1.7B-FP8 Qwen3-1.7B-NVFP4
    uv run python benchmarks/quality_eval.py gsm8k --model Qwen3-1.7B-NVFP4 [--kv-cache-dtype fp8]

wikitext: teacher forced on 8 x 512 tokens of the WikiText-2 *test* split (the NVFP4 calibration
used the train split). Per format: perplexity, mean KL(bf16 || format) and top-1 agreement
with bf16 over every position. The bf16 reference of a model that does not fit the GPU (the 4B,
8 GB) runs in HF transformers on the CPU; the 1.7B reference is our own bf16 engine model
(phase 1 proved it equal to HF).

gsm8k: the first N problems of GSM8K's test split, greedy, through the real engine (paged KV,
batching, CUDA graphs), so --kv-cache-dtype fp8 measures the FP8 KV cache too. Non-thinking
answers (Qwen3-1.7B: enable_thinking=False; the 2507 model has no thinking mode). The answer is
the last number of the reply, compared numerically with the reference after '####'.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import qengine  # noqa: E402,F401  (before flashinfer)

WIKI = ROOT / "models/datasets/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"
GSM8K = ROOT / "models/datasets/gsm8k/main/test-00000-of-00001.parquet"
N_SEQ, SEQ_LEN = 8, 512


def wikitext_ids(model_dir: Path) -> list[list[int]]:
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    text = "".join(pq.read_table(WIKI).column("text").to_pylist())
    ids = Tokenizer.from_file(str(model_dir / "tokenizer.json")).encode(text[:400_000]).ids
    assert len(ids) >= N_SEQ * SEQ_LEN
    return [ids[i * SEQ_LEN:(i + 1) * SEQ_LEN] for i in range(N_SEQ)]


@torch.no_grad()
def logits_engine_model(model_dir: Path, seqs) -> list[torch.Tensor]:
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.model.qwen3 import build_model

    model, _ = build_model(model_dir, "cuda", torch.bfloat16, engine=EngineConfig())
    model.model.rotary_emb.precompute(SEQ_LEN + 8, torch.bfloat16)
    out = [model(torch.tensor(s, device="cuda"), kv_cache=KVCache(model.cfg, SEQ_LEN + 4, "cuda", torch.bfloat16),
                 start_pos=0).float().cpu() for s in seqs]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def logits_hf_cpu(model_dir: Path, seqs) -> list[torch.Tensor]:
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(16)
    hf = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    out = [hf(torch.tensor([s]), use_cache=False).logits[0].float() for s in seqs]
    del hf
    gc.collect()
    return out


def scores(ref, out, seqs) -> dict:
    kl, top1, nll = [], [], []
    for r, o, s in zip(ref, out, seqs):
        lr, lo = r.log_softmax(-1), o.log_softmax(-1)
        kl.append((lr.exp() * (lr - lo)).sum(-1))
        top1.append((r.argmax(-1) == o.argmax(-1)).float())
        nll.append(-lo[:-1].gather(1, torch.tensor(s[1:])[:, None]).squeeze(1))
    nll = torch.cat(nll)
    return {"ppl": nll.mean().exp().item(), "kl": torch.cat(kl).mean().item(),
            "top1": torch.cat(top1).mean().item(), "positions": nll.numel()}


def run_wikitext(a) -> None:
    ref_dir = ROOT / "models" / a.ref
    seqs = wikitext_ids(ref_dir)
    t = time.perf_counter()
    on_cpu = (ref_dir / "model.safetensors.index.json").exists() and "4B" in a.ref
    ref = logits_hf_cpu(ref_dir, seqs) if on_cpu else logits_engine_model(ref_dir, seqs)
    ref_ppl = scores(ref, ref, seqs)["ppl"]
    rows = {a.ref: {"ppl": ref_ppl, "kl": 0.0, "top1": 1.0, "reference": "HF bf16 on CPU" if on_cpu else "engine bf16"}}
    print(f"{a.ref:34s} PPL {ref_ppl:7.3f}  (reference, {time.perf_counter() - t:.0f} s)", flush=True)
    for m in a.models:
        r = scores(ref, logits_engine_model(ROOT / "models" / m, seqs), seqs)
        rows[m] = r
        print(f"{m:34s} PPL {r['ppl']:7.3f} ({r['ppl'] / ref_ppl - 1:+.1%})  KL {r['kl']:.4f}  top-1 {r['top1']:.4f}", flush=True)
    out = ROOT / f"benchmarks/results/quality_wikitext_{a.ref}.json"
    out.write_text(json.dumps({"n_seq": N_SEQ, "seq_len": SEQ_LEN, "rows": rows}, indent=1))
    print(f"wrote {out}")


def last_number(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    v = nums[-1].replace(",", "").rstrip(".")
    return v[:-2] if v.endswith(".0") else v


def run_gsm8k(a) -> None:
    import pyarrow.parquet as pq
    from qengine.config import EngineConfig
    from qengine.engine.llm_engine import LLMEngine
    from qengine.model.qwen3 import build_model
    from qengine.sampling.params import SamplingParams
    from qengine.tokenizer.tokenizer import Qwen3Tokenizer

    d = ROOT / "models" / a.model
    rows = pq.read_table(GSM8K).to_pylist()[:a.n]
    tok = Qwen3Tokenizer(d)
    thinking_model = "<think>" in json.loads((d / "tokenizer_config.json").read_text()).get("chat_template", "")
    kw = {"enable_thinking": False} if thinking_model else {}
    prompts = [tok.encode_chat([{"role": "user", "content": r["question"] +
                                 "\nSolve it step by step. End with the final number only, on its own line."}], **kw)
               for r in rows]
    model, _ = build_model(d, "cuda", torch.bfloat16, engine=EngineConfig())
    eng = LLMEngine(model, tok.eos_token_ids, max_num_seqs=64, max_batched_tokens=2048,
                    kv_cache_dtype=torch.float8_e4m3fn if a.kv_cache_dtype == "fp8" else None, tokenizer=tok)
    t = time.perf_counter()
    reqs = eng.generate(prompts, SamplingParams(max_new_tokens=a.max_new_tokens))
    secs = time.perf_counter() - t
    correct, details = 0, []
    for r, q in zip(rows, reqs):
        reply = tok.decode(q.output_ids, skip_special_tokens=True)
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        pred = last_number(reply)
        try:                                   # numeric match: "57.00" == "57"
            ok = pred is not None and abs(float(pred) - float(gold)) < 1e-6
        except ValueError:
            ok = False
        correct += ok
        details.append({"gold": gold, "pred": pred, "tokens": len(q.output_ids)})
    acc = correct / len(rows)
    tag = f"{a.model}" + ("_kvfp8" if a.kv_cache_dtype == "fp8" else "")
    print(f"{tag:40s} GSM8K {correct}/{len(rows)} = {acc:.1%}  ({secs:.0f} s, "
          f"{sum(x['tokens'] for x in details) / secs:.0f} tok/s generated)")
    out = ROOT / f"benchmarks/results/quality_gsm8k_{tag}.json"
    out.write_text(json.dumps({"model": a.model, "kv_cache_dtype": a.kv_cache_dtype, "n": len(rows), "correct": correct,
                               "accuracy": acc, "max_new_tokens": a.max_new_tokens, "details": details}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("wikitext")
    w.add_argument("--ref", required=True)
    w.add_argument("--models", nargs="+", required=True)
    g = sub.add_parser("gsm8k")
    g.add_argument("--model", required=True)
    g.add_argument("--n", type=int, default=200)
    g.add_argument("--max-new-tokens", type=int, default=1024)
    g.add_argument("--kv-cache-dtype", choices=["auto", "fp8"], default="auto")
    a = ap.parse_args()
    run_wikitext(a) if a.cmd == "wikitext" else run_gsm8k(a)


if __name__ == "__main__":
    main()
