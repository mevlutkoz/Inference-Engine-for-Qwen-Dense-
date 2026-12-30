"""Phase 6, sub-step 5: our NVFP4 checkpoints (scripts/quantize_nvfp4.py) in the real engine model.

The gate, as for FP8 (tests/test_fp8_model.py): every Nvfp4Linear, given its REAL input inside
the real model, matches the reference math on the checkpoint's own unfused tensors (q/k/v and
gate/up separately) within the kernel bound. That checks the NVFP4 parts deterministically: the
loader rows of fused weights and block scales, the shared scalars, the 128x4 tiling in
finalize(), alpha, the activation quantizer's global scale, the GEMM.

Quality against bf16 (perplexity, KL, GSM8K) is measured in sub-step 6, not gated here.
"""

import gc
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

import qengine  # noqa: F401

ENGINE_DIR = Path(__file__).resolve().parents[1]
MODELS = ["Qwen3-1.7B-NVFP4", "Qwen3-4B-Instruct-2507-NVFP4"]
TEXT = "The capital of France is Paris. Türkiye'nin başkenti Ankara'dır, en kalabalık şehri ise İstanbul."

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


@pytest.fixture(autouse=True)
def _free_gpu():
    yield
    gc.collect()
    torch.cuda.empty_cache()


def _dir(name):
    d = ENGINE_DIR / "models" / name
    if not (d / "model.safetensors").exists():
        pytest.skip(f"{name} not built (scripts/quantize_nvfp4.py)")
    return d


@torch.no_grad()
@pytest.mark.parametrize("name", MODELS)
def test_every_nvfp4_layer_matches_reference_on_its_real_input(name):
    import flashinfer
    from safetensors import safe_open
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.model.qwen3 import build_model
    from qengine.quant import nvfp4
    from qengine.quant.nvfp4_linear import Nvfp4Linear

    d = _dir(name)
    model, _ = build_model(d, "cuda", torch.bfloat16, engine=EngineConfig())
    cfg = model.cfg
    parts = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"],
             "o_proj": ["o_proj"], "down_proj": ["down_proj"]}
    f = safe_open(d / "model.safetensors", framework="pt")
    checked, worst = [], {}

    def hook(lname):
        def h(_mod, inp, out):
            prefix, kind = lname.rsplit(".", 1)
            x = inp[0].reshape(-1, inp[0].shape[-1])
            g_in = (1.0 / f.get_tensor(f"{prefix}.{parts[kind][0]}.input_scale")).cuda().reshape(1)
            a4, a_sf = flashinfer.nvfp4_quantize(x, g_in, sfLayout=flashinfer.SfLayout.layout_linear)
            a = nvfp4.dequantize(a4, a_sf.reshape(x.shape[0], -1), g_in)
            refs, dots = [], []
            for p in parts[kind]:
                t = lambda s: f.get_tensor(f"{prefix}.{p}.{s}").cuda()   # noqa: E731
                b = nvfp4.dequantize(t("weight"), t("weight_scale").view(torch.uint8), 1.0 / t("weight_scale_2"))
                refs.append(a @ b.T)
                dots.append(a.abs() @ b.abs().T)
            ref, dot = torch.cat(refs, -1), torch.cat(dots, -1)
            bound = 2.0**-8 * ref.abs() + 2 * x.shape[-1] * 2.0**-24 * dot
            excess = ((out.reshape(ref.shape).float() - ref).abs() - bound).max().item()
            worst[lname] = max(worst.get(lname, -1e30), excess)
            checked.append(lname)
        return h

    for n, m in model.named_modules():
        if isinstance(m, Nvfp4Linear):
            m.register_forward_hook(hook(n))
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    g = torch.Generator().manual_seed(0)
    prompts = [torch.tensor(tok.encode(TEXT).ids), torch.randint(0, 151643, (300,), generator=g)]
    model.model.rotary_emb.precompute(400, torch.bfloat16)
    for ids in prompts:
        kv = KVCache(cfg, len(ids) + 16, "cuda", torch.bfloat16)
        model(ids.cuda(), kv_cache=kv, start_pos=0)
    del model, kv
    assert len(set(checked)) == 4 * cfg.num_hidden_layers
    bad = {k: v for k, v in worst.items() if v > 0}
    print(f"\n{name}: checked {len(checked)} layer calls, worst excess over the bound {max(worst.values()):.3e}")
    assert not bad, f"layers outside the kernel bound: {list(bad.items())[:5]}"


@torch.no_grad()
@pytest.mark.parametrize("name", MODELS)
def test_nvfp4_model_answers_a_simple_question(name):
    """A smoke test of the whole model, not a quality measurement (sub-step 6 measures that)."""
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.model.qwen3 import build_model

    d = _dir(name)
    model, _ = build_model(d, "cuda", torch.bfloat16, engine=EngineConfig())
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    # Qwen3-1.7B thinks by default: the empty think block is the template's enable_thinking=False.
    think = "<think>\n\n</think>\n\n" if "1.7B" in name else ""
    prompt = ("<|im_start|>user\nWhat is the capital of Turkey? Answer in one sentence.<|im_end|>\n"
              f"<|im_start|>assistant\n{think}")
    ids = torch.tensor(tok.encode(prompt).ids, device="cuda")
    model.model.rotary_emb.precompute(256, torch.bfloat16)
    kv = KVCache(model.cfg, 128, "cuda", torch.bfloat16)
    logits = model(ids, kv_cache=kv, start_pos=0, last_only=True)
    out, pos = [], len(ids)
    for _ in range(30):
        nxt = int(logits[-1].argmax())
        if nxt in (151643, 151645):
            break
        out.append(nxt)
        logits = model(torch.tensor([nxt], device="cuda"), kv_cache=kv, start_pos=pos, last_only=True)
        pos += 1
    del model, kv
    answer = tok.decode(out)
    print(f"\n{name}: {answer!r}")
    assert "Ankara" in answer


@torch.no_grad()
def test_nvfp4_graph_decode_equals_eager():
    """CUDA-graph decode (11 requests in the 16 bucket) == eager on the same 16 rows: the
    finalized scales, alpha and g_in are fixed GPU tensors a graph can replay."""
    from qengine.cache.paged_kv_cache import PagedKVCache, SequenceBlocks
    from qengine.config import EngineConfig
    from qengine.engine.model_runner import ModelRunner, StepRequest
    from qengine.model.qwen3 import build_model

    model, _ = build_model(_dir(MODELS[0]), "cuda", torch.bfloat16, engine=EngineConfig())
    cache = PagedKVCache(model.cfg, 300, "cuda", torch.bfloat16)
    eager = ModelRunner(model, cache, cuda_graph=False)
    graph = ModelRunner(model, cache, cuda_graph=True)
    seqs, lens = [], []
    for i in range(11):
        prompt = [1000 + 7 * i + j for j in range(5 + 9 * i)]
        s = SequenceBlocks()
        s.grow(cache.pool, len(prompt) + 4)
        eager.forward([StepRequest(s, prompt, 0)])
        seqs.append(s)
        lens.append(len(prompt))
    reqs = [StepRequest(s, [700 + i], n) for i, (s, n) in enumerate(zip(seqs, lens))]
    try:
        out_g = graph.forward(reqs).clone()
        dummy = SequenceBlocks()
        dummy.blocks = [cache.pool.null_block]
        out_e = eager.forward(reqs + [StepRequest(dummy, [0], 0) for _ in range(16 - 11)])[:11].clone()
    finally:
        for s in seqs:
            s.free(cache.pool)
    del eager, graph, cache, model
    assert torch.equal(out_e, out_g)


@torch.no_grad()
def test_nvfp4_engine_adds_no_more_noise_than_the_model_has_between_two_exact_orders():
    """Criterion approved by the user on 2026-12-30 (phase-6-plan change log), fixed before measuring.

    Phase 3's "alone == together, or a near-tie" cannot hold for NVFP4: measured, mm_fp4 is
    row-invariant, but a 1-ulp difference elsewhere (attention for 1 vs many queries) re-rounds
    whole 16-value blocks and grows 15-20x through the layers, far beyond one bf16 step.
    So: prompts = prefixes of one WikiText text; the engine runs them together (batching,
    chunked prefill, prefix caching; a second round is all cache hits). Teacher forced (the
    prompt tokens are fixed): mean KL(one-shot || engine) at each prompt's last position must be
    <= 2 x mean KL(one-shot || token-by-token) at the same positions, i.e. the engine is no
    farther from one exact order of the math than another exact order is (x2 margin). A real
    engine bug (wrong position, wrong KV block) gives KL of order 1 or more."""
    import pyarrow.parquet as pq
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.engine.llm_engine import LLMEngine
    from qengine.model.qwen3 import build_model
    from qengine.sampling.params import SamplingParams

    d = _dir(MODELS[0])
    wiki = ENGINE_DIR / "models/datasets/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"
    if not wiki.exists():
        pytest.skip("WikiText-2 not downloaded")
    text = "".join(pq.read_table(wiki).column("text").to_pylist()[:80])
    n = 300
    ids = Tokenizer.from_file(str(d / "tokenizer.json")).encode(text).ids[:n]
    lengths = list(range(20, n + 1, 14))                    # 21 prompts, 16-token blocks shared
    model, _ = build_model(d, "cuda", torch.bfloat16, engine=EngineConfig())
    model.model.rotary_emb.precompute(n + 8, torch.bfloat16)
    x = torch.tensor(ids, device="cuda")
    kv = KVCache(model.cfg, n + 4, "cuda", torch.bfloat16)
    one_shot = model(x, kv_cache=kv, start_pos=0).float()
    kv = KVCache(model.cfg, n + 4, "cuda", torch.bfloat16)
    by_token = torch.cat([model(x[i:i + 1], kv_cache=kv, start_pos=i).float() for i in range(n)])
    del kv
    eng = LLMEngine(model, max_num_seqs=32, max_batched_tokens=512, detokenize=False)
    sp = SamplingParams(max_new_tokens=1, ignore_eos=True, keep_logits=True)
    rounds = [torch.stack([r.step_logits[0] for r in eng.generate([ids[:L] for L in lengths], sp)]).cuda()
              for _ in range(2)]
    del eng, model
    pos = [L - 1 for L in lengths]

    def kl(p, q):
        lp, lq = p.log_softmax(-1), q.log_softmax(-1)
        return (lp.exp() * (lp - lq)).sum(-1).mean().item()

    floor = kl(one_shot[pos], by_token[pos])
    got = [kl(one_shot[pos], r) for r in rounds]
    print(f"\nKL(one-shot || token-by-token) {floor:.3e}; KL(one-shot || engine) round 1 {got[0]:.3e}, "
          f"round 2 (cached) {got[1]:.3e}")
    assert max(got) <= 2 * floor
