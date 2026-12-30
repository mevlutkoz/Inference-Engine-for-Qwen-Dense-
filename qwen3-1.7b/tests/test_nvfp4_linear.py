"""Phase 6, sub-step 5: NVFP4 config, our quantizer/exporter, Nvfp4Linear and the loader.

Model-level checks on the real Qwen3-1.7B-NVFP4 are in tests/test_nvfp4_model.py.
"""

import json
from pathlib import Path

import pytest
import torch

import qengine  # noqa: F401
from qengine.config import Qwen3Config, UnsupportedConfigError
from qengine.quant import nvfp4
from qengine.quant.nvfp4_export import SCALE_DEN, export_nvfp4, g_of, quantize_group, scale_of

ENGINE_DIR = Path(__file__).resolve().parents[1]
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


@pytest.fixture(scope="module", autouse=True)
def _free_gpu_after_module():
    yield                     # see tests/test_quant_kernels.py: later tests start engines in other processes
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------------------- config

def _cfg(qc):
    raw = json.loads((ENGINE_DIR / "models" / "Qwen3-1.7B" / "config.json").read_text())
    raw["quantization_config"] = qc
    return raw


MODELOPT = {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16,
            "kv_cache_quant_algo": None, "exclude_modules": ["lm_head"]}


def test_modelopt_nvfp4_config_is_accepted():
    assert Qwen3Config.from_dict(_cfg(MODELOPT)).quant_method == "nvfp4"


@pytest.mark.parametrize("change,match", [
    ({"quant_algo": "FP8"}, "quant_algo"),
    ({"quant_algo": "W4A8_AWQ"}, "quant_algo"),
    ({"group_size": 32}, "group_size"),
    ({"kv_cache_quant_algo": "FP8"}, "kv_cache_quant_algo"),
    ({"exclude_modules": ["lm_head", "model.layers.0.mlp.down_proj"]}, "unquantized"),
])
def test_unsupported_nvfp4_variants_are_refused(change, match):
    with pytest.raises(UnsupportedConfigError, match=match):
        Qwen3Config.from_dict(_cfg({**MODELOPT, **change}))


# ---------------------------------------------------------------------------- quantizer

def test_stored_scale_gives_back_the_quantizers_global_scale():
    """The file stores s = amax / 2688; the engine uses g = 1 / s; quantize_group uses that same
    g, not 2688 / amax (they can differ by one fp32 rounding)."""
    for amax in [1e-3, 0.37, 1.0, 2.234375, 912.0, 16320.0]:
        s = scale_of(amax)
        assert s.dtype == torch.float32 and s.dim() == 0
        assert s.item() == pytest.approx(amax / SCALE_DEN, rel=1e-7)
        assert torch.equal(g_of(s), (1.0 / s).reshape(()))


@cuda
def test_quantize_group_shares_scales_and_matches_quantizing_the_fused_matrix():
    g = torch.Generator(device="cuda").manual_seed(0)
    ws = [torch.randn(n, 256, device="cuda", generator=g).bfloat16() * s for n, s in [(256, 0.02), (128, 0.5), (128, 0.1)]]
    qs = quantize_group(ws, input_amax=7.5)
    assert len({q["weight_scale_2"].item() for q in qs}) == 1     # one alpha for the fused GEMM
    assert all(q["input_scale"].item() == scale_of(7.5).item() for q in qs)
    assert qs[0]["weight_scale_2"].item() == scale_of(max(w.float().abs().max().item() for w in ws)).item()
    fused, fused_sf = nvfp4.quantize(torch.cat(ws), g_of(qs[0]["weight_scale_2"]).cuda())
    assert torch.equal(torch.cat([q["weight"] for q in qs]), fused.cpu())
    assert torch.equal(torch.cat([q["weight_scale"].view(torch.uint8) for q in qs]), fused_sf.cpu())
    with pytest.raises(ValueError, match="multiples of 128"):
        quantize_group([torch.zeros(100, 256, device="cuda", dtype=torch.bfloat16)], 1.0)


def _block_err(x, packed, sf, g, weight=None):
    e = (nvfp4.dequantize(packed, sf, g) - x.float()) ** 2
    if weight is not None:
        e = e * weight.float()
    return e.reshape(x.shape[0], -1, nvfp4.BLOCK).sum(-1)


@cuda
def test_scale_search_with_only_the_rtn_ratio_is_rtn():
    w = (torch.randn(256, 512, device="cuda") * 0.03).bfloat16()
    g = nvfp4.global_scale(w.float().abs().max())
    q0, sf0 = nvfp4.quantize(w, g)
    q1, sf1 = nvfp4.quantize_scale_search(w, g, ratios=(1.0,))
    assert torch.equal(q0, q1) and torch.equal(sf0, sf1)
    with pytest.raises(ValueError, match="1.0"):
        nvfp4.quantize_scale_search(w, g, ratios=(0.9, 1.1))


@cuda
@pytest.mark.parametrize("weighted", [False, True])
def test_scale_search_is_never_worse_than_rtn_in_any_block(weighted):
    """On its own objective, per block, and through the ordinary dequantize(): the output is a
    valid NVFP4 tensor and the search can only improve on RTN (RTN's scale is a candidate)."""
    g0 = torch.Generator(device="cuda").manual_seed(3)
    w = (torch.randn(512, 1024, device="cuda", generator=g0) * 0.03)
    w[:, ::50] *= 8.0                                         # some large weights per row
    w = w.bfloat16()
    col = torch.rand(1024, device="cuda", generator=g0) ** 4 if weighted else None
    g = nvfp4.global_scale(w.float().abs().max())
    q0, sf0 = nvfp4.quantize(w, g)
    q1, sf1 = nvfp4.quantize_scale_search(w, g, weight=col)
    e0, e1 = _block_err(w, q0, sf0, g, col), _block_err(w, q1, sf1, g, col)
    assert (e1 <= e0).all()
    print(f"\n{'weighted' if weighted else 'plain'} squared error: search / RTN = {(e1.sum() / e0.sum()).item():.3f}, "
          f"blocks with another scale {(sf0 != sf1).float().mean().item():.1%}")
    assert e1.sum() < e0.sum()                                # it does find better scales


# ------------------------------------------------------------------------------ the layer

def _layer(n, k, x_amax, seed=0):
    from qengine.quant.nvfp4_linear import Nvfp4Linear

    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
    (q,) = quantize_group([w], x_amax)
    lin = Nvfp4Linear(k, n).cuda()
    with torch.no_grad():
        for name, t in q.items():
            getattr(lin, name).copy_(t)
    return lin, q


def _reference(x, q):
    """fp32 dequant(a) @ dequant(w)^T, activations quantized by FlashInfer (plain layout), i.e.
    the same codes the layer computes, so the kernel bound of test_quant_kernels.py applies."""
    import flashinfer

    g_in = g_of(q["input_scale"]).cuda().reshape(1)
    a4, a_sf = flashinfer.nvfp4_quantize(x, g_in, sfLayout=flashinfer.SfLayout.layout_linear)
    a = nvfp4.dequantize(a4, a_sf.reshape(x.shape[0], -1), g_in)
    b = nvfp4.dequantize(q["weight"].cuda(), q["weight_scale"].view(torch.uint8).cuda(),
                         g_of(q["weight_scale_2"]).cuda())
    return a @ b.T, a.abs() @ b.abs().T


@cuda
@pytest.mark.parametrize("t", [1, 7, 300])
@pytest.mark.parametrize("n,k", [(512, 256), (1024, 2048), (2048, 6144)])
def test_nvfp4_linear_matches_reference_math(t, n, k):
    g = torch.Generator(device="cuda").manual_seed(t)
    x = torch.randn(t, k, device="cuda", generator=g)
    x[:, ::97] *= 20.0                                   # outlier channels
    x = x.bfloat16()
    lin, q = _layer(n, k, x.float().abs().max().item())
    lin.finalize()
    y = lin(x.view(1, t, k))                              # leading dims are kept
    assert y.shape == (1, t, n) and y.dtype == torch.bfloat16
    ref, dot = _reference(x, q)
    bound = 2.0**-8 * ref.abs() + 2 * k * 2.0**-24 * dot
    worst = ((y.view(t, n).float() - ref).abs() - bound).max().item()
    assert worst <= 0, f"error exceeds the bound by {worst:.3e}"


@cuda
@pytest.mark.parametrize("n,k", [(4096, 2048), (2048, 6144)])
def test_nvfp4_linear_rows_do_not_depend_on_the_batch(n, k):
    """Every output row is bit-identical whatever the number of rows M (static activation
    scale: a row's quantization reads only that row). Measured before this test: true for
    M = 1..2048. The batched engine's NVFP4 differences therefore come from other ops."""
    g = torch.Generator(device="cuda").manual_seed(1)
    x = (torch.randn(2048, k, device="cuda", generator=g) * 3).bfloat16()
    lin, _ = _layer(n, k, x_amax=30.0)
    lin.finalize()
    full = lin(x)
    for m in [1, 5, 64, 65, 129, 300, 1024]:
        assert torch.equal(lin(x[:m]), full[:m]), f"M={m}"
        assert torch.equal(lin(x[m - 1:m + 1]), full[m - 1:m + 1]), f"rows {m - 1}..{m} alone"


@cuda
def test_finalize_tiles_the_scales_once_and_is_required():
    lin, q = _layer(256, 256, 3.0)
    x = torch.randn(4, 256, device="cuda").bfloat16()
    with pytest.raises(RuntimeError, match="before finalize"):
        lin(x)
    lin.finalize()
    assert torch.equal(lin.weight_scale.view(torch.uint8).cpu(),
                       nvfp4.swizzle_128x4(q["weight_scale"].view(torch.uint8)))
    assert lin.alpha.item() == (q["input_scale"] * q["weight_scale_2"]).item()
    with pytest.raises(RuntimeError, match="twice"):
        lin.finalize()


@cuda
def test_activation_above_the_calibrated_range_saturates_without_nan():
    """Static scales: an input larger than calibration saw clips (block scale capped at 448)
    instead of overflowing to inf/NaN."""
    lin, _ = _layer(256, 256, x_amax=1.0)
    lin.finalize()
    x = torch.full((2, 256), 1000.0, device="cuda").bfloat16()
    y = lin(x)
    assert torch.isfinite(y).all()


# ---------------------------------------------------------------- export -> load, tiny model

def _tiny_bf16_checkpoint(d: Path) -> dict:
    from safetensors.torch import save_file

    raw = json.loads((ENGINE_DIR / "models" / "Qwen3-0.6B" / "config.json").read_text())
    raw.update(hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=2,
               num_key_value_heads=1, head_dim=128, vocab_size=1024, tie_word_embeddings=True)
    raw.pop("quantization_config", None)
    cfg = Qwen3Config.from_dict(raw)
    g = torch.Generator().manual_seed(0)
    t = {"model.embed_tokens.weight": torch.randn(1024, 256, generator=g).bfloat16(),
         "model.norm.weight": torch.ones(256).bfloat16()}
    shapes = {"self_attn.q_proj": (cfg.q_size, 256), "self_attn.k_proj": (cfg.kv_size, 256),
              "self_attn.v_proj": (cfg.kv_size, 256), "self_attn.o_proj": (256, cfg.q_size),
              "mlp.gate_proj": (512, 256), "mlp.up_proj": (512, 256), "mlp.down_proj": (256, 512)}
    for i in range(2):
        p = f"model.layers.{i}."
        for name, (n, k) in shapes.items():
            t[f"{p}{name}.weight"] = (torch.randn(n, k, generator=g) * 0.05).bfloat16()
        for norm in ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"]:
            t[f"{p}{norm}.weight"] = torch.ones(128 if "_norm" in norm and "self_attn" in norm else 256).bfloat16()
    d.mkdir()
    save_file(t, d / "model.safetensors")
    (d / "config.json").write_text(json.dumps(raw))
    return {f"model.layers.{i}.{name}": 4.0 for i in range(2) for name in shapes}


@cuda
def test_exported_checkpoint_loads_and_a_disagreeing_fused_scale_is_refused(tmp_path):
    from safetensors.torch import load_file, save_file
    from qengine.config import EngineConfig
    from qengine.model.loader import WeightLoadError
    from qengine.model.qwen3 import build_model
    from qengine.quant.nvfp4_linear import Nvfp4Linear

    amax = _tiny_bf16_checkpoint(tmp_path / "bf16")
    export_nvfp4(tmp_path / "bf16", tmp_path / "nvfp4", amax, {"test": True})
    assert json.loads((tmp_path / "nvfp4" / "config.json").read_text())["quantization_config"] == MODELOPT
    model, rep = build_model(tmp_path / "nvfp4", "cuda", torch.bfloat16, engine=EngineConfig())
    lins = [m for m in model.modules() if isinstance(m, Nvfp4Linear)]
    assert len(lins) == 4 * 2 and all(m.finalized for m in lins)
    assert lins[0].alpha.item() == (scale_of(4.0) * lins[0].weight_scale_2).item()
    with pytest.raises(ValueError, match="batch_invariant"):
        build_model(tmp_path / "nvfp4", "cuda", torch.bfloat16, engine=EngineConfig(batch_invariant=True))

    # One piece of a fused projection with another input scale: one alpha cannot serve both.
    t = load_file(tmp_path / "nvfp4" / "model.safetensors")
    t["model.layers.1.self_attn.k_proj.input_scale"] = scale_of(5.0)
    save_file(t, tmp_path / "nvfp4" / "model.safetensors")
    with pytest.raises(WeightLoadError, match="differs"):
        build_model(tmp_path / "nvfp4", "cuda", torch.bfloat16, engine=EngineConfig())
