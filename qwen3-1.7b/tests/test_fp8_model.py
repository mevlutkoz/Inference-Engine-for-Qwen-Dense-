"""Phase 6, sub-step 2: the whole Qwen3-1.7B-FP8 model in our engine vs an independent reference.

Three models, each run alone and freed before the next (8 GB VRAM):
  ours     our engine (fused projections, Triton activation quantization, FlashInfer FP8 GEMM,
           KV-cache prefill path) on the official FP8 checkpoint
  ref      HF transformers' Qwen3 with plain-PyTorch FP8 linears (tests/fp8_reference.py)
  bf16     HF transformers on the original bf16 checkpoint

Criteria (changed on 2026-12-30 with the user's approval; see docs/phase-6-plan.md change log):
  * the GATE is test_every_fp8_layer_matches_reference_on_its_real_input: every FP8 layer,
    given its real input inside the real model, matches the reference math on the
    checkpoint's unfused tensors within the kernel bound. Deterministic and strict.
  * end to end: mean KL(ref64 || ours) over all positions of all prompts <= 2 x mean
    KL(ref64 || ref32). ref32 and ref64 are the same reference with fp32 and fp64 summation:
    two correct implementations. Our engine may not be farther from the exact FP8 math than
    another correct implementation is (x2 margin). Top-1 agreement is reported, not gated.
  * why not the first criterion (KL(ref || ours) <= KL(ref || bf16) / 4, fixed before
    measuring): measured, dynamic FP8 amplifies a 1-bit difference. Layer 0 of a 1-token
    prompt differed in 1 of 12288 outputs (one bf16 step of summation order); in layer 3 a
    single differing input element changed 360 outputs, because it was its 128-group's max and
    re-scaled the whole group. The two correct references differ by as much as ours does
    (26 tokens: KL 2.6e-2 between ref32 and ref64, 1.2e-2 for ours vs ref64).
(Phase 1's bf16 criterion, "argmax equal except proven near-ties within one bf16 step", cannot
carry over for the same reason: near-ties are much wider in FP8.)
"""

import gc
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

import qengine  # noqa: F401
from tests.fp8_reference import mean_kl, run_reference_fp8

ENGINE_DIR = Path(__file__).resolve().parents[1]
FP8_DIR = ENGINE_DIR / "models" / "Qwen3-1.7B-FP8"
BF16_DIR = ENGINE_DIR / "models" / "Qwen3-1.7B"
TEXT = "The capital of France is Paris. Türkiye'nin başkenti Ankara'dır, en kalabalık şehri ise İstanbul."
LENGTHS = ["one", "short", "long"]

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU"),
    pytest.mark.skipif(not (FP8_DIR / "model.safetensors").exists(), reason="Qwen3-1.7B-FP8 not downloaded"),
]


def _prompts():
    tok = Tokenizer.from_file(str(FP8_DIR / "tokenizer.json"))
    short = torch.tensor(tok.encode(TEXT).ids)
    g = torch.Generator().manual_seed(0)
    return {"one": short[:1], "short": short, "long": torch.randint(0, 151643, (1000,), generator=g)}


@torch.no_grad()
def _run_ours(ids_list):
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.model.qwen3 import build_model
    from qengine.quant.linear import Fp8Linear

    torch.cuda.reset_peak_memory_stats()
    model, report = build_model(FP8_DIR, "cuda", torch.bfloat16, engine=EngineConfig())
    weights = torch.cuda.memory_allocated()
    fp8_mods = [m for m in model.modules() if isinstance(m, Fp8Linear)]
    info = {
        "num_fp8": len(fp8_mods),
        "fp8_dtypes": {m.weight.dtype for m in fp8_mods},
        "scale_dtypes": {m.weight_scale_inv.dtype for m in fp8_mods},
        "lm_head_dtype": model.lm_head.weight.dtype,
        "tied": model.lm_head.weight is model.model.embed_tokens.weight,
        "tied_checked": report.tied_lm_head_checked,
        "weight_bytes": weights,
        "layers": model.cfg.num_hidden_layers,
        "qkv_scale_k_rows": model.model.layers[5].self_attn.qkv_proj.weight_scale_inv[
            model.cfg.q_size // 128:(model.cfg.q_size + model.cfg.kv_size) // 128].cpu(),
    }
    # The engine builds the RoPE cos/sin table once at startup; this test drives the model directly.
    model.model.rotary_emb.precompute(max(len(i) for i in ids_list) + 16, torch.bfloat16)
    out = []
    for ids in ids_list:
        kv = KVCache(model.cfg, len(ids) + 16, "cuda", torch.bfloat16)
        out.append(model(ids.cuda(), kv_cache=kv, start_pos=0).float().cpu())
        del kv
    info["peak"] = torch.cuda.max_memory_allocated()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, info


@pytest.fixture(scope="module")
def runs():
    from qengine.model.compare import run_hf

    prompts = _prompts()
    ids_list = [prompts[k] for k in LENGTHS]
    ours, info = _run_ours(ids_list)
    ref32 = run_reference_fp8(FP8_DIR, ids_list, torch.float32)
    ref64 = run_reference_fp8(FP8_DIR, ids_list, torch.float64)
    hf_runs, _ = run_hf(BF16_DIR, ids_list, torch.bfloat16)
    bf16 = [r["lm_head"] for r in hf_runs]
    yield {k: (o, r32, r64, b) for k, o, r32, r64, b in zip(LENGTHS, ours, ref32, ref64, bf16)}, info
    gc.collect()
    torch.cuda.empty_cache()


def test_fp8_model_is_built_and_loaded_as_fp8(runs):
    from safetensors import safe_open

    _, info = runs
    assert info["num_fp8"] == 4 * info["layers"]            # fused qkv, o, gate_up, down per layer
    assert info["fp8_dtypes"] == {torch.float8_e4m3fn}
    assert info["scale_dtypes"] == {torch.float32}
    assert info["lm_head_dtype"] == torch.bfloat16 and info["tied"] and info["tied_checked"]
    # Fused scale rows landed at the right place: layer 5's k_proj scales sit after q's.
    with safe_open(FP8_DIR / "model.safetensors", framework="pt") as f:
        k_scales = f.get_tensor("model.layers.5.self_attn.k_proj.weight_scale_inv").float()
    assert torch.equal(info["qkv_scale_k_rows"], k_scales)
    print(f"\nweights in VRAM {info['weight_bytes'] / 1e9:.3f} GB, peak {info['peak'] / 2**30:.2f} GiB")


def test_fp8_engine_is_as_close_to_exact_fp8_math_as_a_correct_implementation(runs):
    data, _ = runs
    rows = {k: data[k] for k in LENGTHS}
    cat = lambda i: torch.cat([rows[k][i] for k in LENGTHS])  # noqa: E731  (all positions pooled)
    ours, ref32, ref64, bf16 = cat(0), cat(1), cat(2), cat(3)
    for k, (o, r32, r64, b) in rows.items():
        print(f"\n{k:5s} ({r64.shape[0]:4d} tok): KL(ref64||ours) {mean_kl(r64, o):.3e}  "
              f"KL(ref64||ref32) {mean_kl(r64, r32):.3e}  KL(ref64||bf16) {mean_kl(r64, b):.3e}")
    kl_ours, kl_floor, kl_quant = mean_kl(ref64, ours), mean_kl(ref64, ref32), mean_kl(ref64, bf16)
    top1 = lambda a: (a.argmax(-1) == ref64.argmax(-1)).float().mean().item()  # noqa: E731
    print(f"pooled ({ref64.shape[0]} positions): KL(ref64||ours) {kl_ours:.3e}  noise floor "
          f"KL(ref64||ref32) {kl_floor:.3e}  ratio {kl_ours / kl_floor:.2f}  | quantization effect "
          f"KL(ref64||bf16) {kl_quant:.3e} | top-1 vs ref64: ours {top1(ours):.4f}  ref32 {top1(ref32):.4f}  "
          f"bf16 {top1(bf16):.4f}")
    assert kl_ours <= 2 * kl_floor


@torch.no_grad()
def test_every_fp8_layer_matches_reference_on_its_real_input():
    """Lockstep check, immune to FP8's amplification of 1-bit differences: during a real
    prefill through our engine, every Fp8Linear's actual input is also pushed through the
    reference math with the checkpoint's own UNFUSED tensors (q/k/v, gate/up separately), and
    the outputs must agree within the kernel bound of tests/test_quant_kernels.py. This checks
    the FP8-specific parts deterministically: loader rows and scale rows of the fused weights,
    the activation quantizer, the GEMM, inside the real model."""
    from safetensors import safe_open
    from qengine.cache.kv_cache import KVCache
    from qengine.config import EngineConfig
    from qengine.model.qwen3 import build_model
    from qengine.quant import fp8
    from qengine.quant.linear import Fp8Linear

    model, _ = build_model(FP8_DIR, "cuda", torch.bfloat16, engine=EngineConfig())
    cfg = model.cfg
    parts = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"],
             "o_proj": ["o_proj"], "down_proj": ["down_proj"]}
    f = safe_open(FP8_DIR / "model.safetensors", framework="pt")
    checked, worst = [], {}

    def hook(name):
        def h(_mod, inp, out):
            prefix, kind = name.rsplit(".", 1)
            x = inp[0].reshape(-1, inp[0].shape[-1])
            a = fp8.dequantize_act(*fp8.quantize_act(x))
            refs, dots = [], []
            for p in parts[kind]:
                b = fp8.dequantize_weight(f.get_tensor(f"{prefix}.{p}.weight").cuda(),
                                          f.get_tensor(f"{prefix}.{p}.weight_scale_inv").cuda().float())
                refs.append(a @ b.T)
                dots.append(a.abs() @ b.abs().T)
            ref, dot = torch.cat(refs, -1), torch.cat(dots, -1)
            bound = 2.0**-8 * ref.abs() + 2 * x.shape[-1] * 2.0**-24 * dot
            excess = ((out.reshape(ref.shape).float() - ref).abs() - bound).max().item()
            worst[name] = max(worst.get(name, -1e30), excess)
            checked.append(name)
        return h

    for n, m in model.named_modules():
        if isinstance(m, Fp8Linear):
            m.register_forward_hook(hook(n))
    prompts = _prompts()
    model.model.rotary_emb.precompute(1100, torch.bfloat16)
    for key in ["short", "long"]:
        ids = prompts[key]
        kv = KVCache(cfg, len(ids) + 16, "cuda", torch.bfloat16)
        model(ids.cuda(), kv_cache=kv, start_pos=0)
    del model, kv
    gc.collect()
    torch.cuda.empty_cache()
    assert len(set(checked)) == 4 * cfg.num_hidden_layers
    bad = {k: v for k, v in worst.items() if v > 0}
    print(f"\nchecked {len(checked)} layer calls, worst excess over the bound {max(worst.values()):.3e}")
    assert not bad, f"layers outside the kernel bound: {list(bad.items())[:5]}"
