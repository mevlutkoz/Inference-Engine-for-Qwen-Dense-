"""Phase 6, sub-step 2: FP8 activation quantization kernel, Fp8Linear, FP8 config parsing."""

import json
from pathlib import Path

import pytest
import torch

import qengine  # noqa: F401
from qengine.config import Qwen3Config, UnsupportedConfigError
from qengine.kernels.fp8_quant import fp8_act_quant
from qengine.quant import fp8
from qengine.quant.linear import Fp8Linear

ENGINE_DIR = Path(__file__).resolve().parents[1]
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


@pytest.fixture(scope="module", autouse=True)
def _free_gpu_after_module():
    yield                     # see tests/test_quant_kernels.py: later tests start engines in other processes
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def _x(t, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(t, k, device="cuda", generator=g)
    x[:, ::97] *= 50.0                     # outlier channels
    if t > 2:
        x[1] = 0.0                         # an all-zero token: tiny scale, zero codes
    return x.to(torch.bfloat16)


@cuda
@pytest.mark.parametrize("t,k", [(1, 2048), (7, 2560), (300, 6144), (64, 9728)])
def test_triton_act_quant_is_bit_identical_to_reference(t, k):
    x = _x(t, k, seed=t + k)
    q, s = fp8_act_quant(x)
    q_ref, s_ref = fp8.quantize_act(x)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32 and s.shape == (t, k // 128)
    assert torch.equal(s, s_ref)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))


@cuda
def test_triton_act_quant_reads_strided_rows():
    """The attention output reaches o_proj as a view with a row stride: rows must be read via
    the stride, not assumed contiguous."""
    big = _x(5, 4096)
    x = big[:, :2048]                                  # row stride 4096, columns contiguous
    q, s = fp8_act_quant(x)
    q_ref, s_ref = fp8.quantize_act(x.contiguous())
    assert torch.equal(s, s_ref) and torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))


@cuda
@pytest.mark.parametrize("t", [1, 7, 300])
def test_fp8_linear_matches_reference_math(t):
    """Same bound as tests/test_quant_kernels.py: one bf16 rounding + fp32 summation bound."""
    n, k = 1536, 2560
    w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    lin = Fp8Linear(k, n).cuda()
    wq, ws = fp8.quantize_weight(w)
    lin.weight.copy_(wq)
    lin.weight_scale_inv.copy_(ws)
    x = _x(t, k, seed=t)
    y = lin(x)
    assert y.shape == (t, n) and y.dtype == torch.bfloat16
    a = fp8.dequantize_act(*fp8.quantize_act(x))
    b = fp8.dequantize_weight(wq, ws)
    ref, abs_dot = a @ b.T, a.abs() @ b.abs().T
    bound = 2.0**-8 * ref.abs() + 2 * k * 2.0**-24 * abs_dot
    assert ((y.float() - ref).abs() <= bound).all()


def test_fp8_linear_refuses_non_block_shapes():
    with pytest.raises(ValueError, match="multiple of the FP8 block size"):
        Fp8Linear(2048, 1000)


# --------------------------------------------------------------------------- config

def _cfg(qc):
    raw = json.loads((ENGINE_DIR / "models" / "Qwen3-1.7B" / "config.json").read_text())
    raw["quantization_config"] = qc
    return raw


OFFICIAL = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]}


def test_official_fp8_configs_parse():
    assert Qwen3Config.from_dict(_cfg(None)).quant_method is None
    assert Qwen3Config.from_dict(_cfg(OFFICIAL)).quant_method == "fp8"
    for name in ["Qwen3-1.7B-FP8", "Qwen3-4B-Instruct-2507-FP8"]:
        d = ENGINE_DIR / "models" / name
        if (d / "config.json").exists():
            assert Qwen3Config.from_model_dir(d).quant_method == "fp8"


@pytest.mark.parametrize("change,match", [
    ({"activation_scheme": "static"}, "activation_scheme"),
    ({"weight_block_size": [64, 64]}, "weight_block_size"),
    ({"fmt": "e5m2"}, "fmt"),
    ({"quant_method": "gptq"}, "quant_method"),
    ({"modules_to_not_convert": ["model.layers.3.mlp.down_proj"]}, "unquantized"),
])
def test_unsupported_fp8_variants_are_refused(change, match):
    with pytest.raises(UnsupportedConfigError, match=match):
        Qwen3Config.from_dict(_cfg({**OFFICIAL, **change}))
