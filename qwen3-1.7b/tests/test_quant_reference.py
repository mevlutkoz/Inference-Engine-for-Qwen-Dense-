"""Phase 6, sub-step 1: the reference FP8 / NVFP4 math (plain PyTorch, no fast kernels).

These tests pin down the formats themselves, with hand-checkable values, so that the kernel
tests (test_quant_kernels.py) can trust the reference they compare against.
"""

from pathlib import Path

import pytest
import torch

from qengine.quant import fp8, nvfp4

ENGINE_DIR = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- FP8 block-wise

def test_fp8_weight_block_max_maps_to_448_and_scales_have_block_shape():
    torch.manual_seed(0)
    w = torch.randn(256, 384) * 0.02
    w[3, 200] = 1.5                                    # an outlier in block (0, 1)
    wq, s = fp8.quantize_weight(w)
    assert wq.dtype == torch.float8_e4m3fn and wq.shape == w.shape
    assert s.shape == (2, 3) and s.dtype == torch.float32
    assert s[0, 1] == pytest.approx(1.5 / 448)
    assert wq[3, 200].float().item() == 448.0          # the block max lands exactly on 448
    # The outlier only changed its own block's scale: block (1, 1) is untouched.
    assert s[1, 1] == pytest.approx(w[128:, 128:256].abs().max().item() / 448)


def test_fp8_error_is_within_e4m3_rounding():
    """E4M3 keeps 3 mantissa bits: relative rounding error <= 2^-4 for normal values; below the
    smallest normal (2^-6) the spacing is 2^-9, so absolute error <= 2^-10 (in scaled units)."""
    torch.manual_seed(1)
    w = torch.randn(128, 256) * torch.logspace(-3, 0, 256)   # many magnitudes per block
    wq, s = fp8.quantize_weight(w)
    err = (fp8.dequantize_weight(wq, s) - w).abs()
    scale = s.repeat_interleave(128, 0).repeat_interleave(128, 1)
    bound = torch.maximum(w.abs() * 2.0**-4, scale * 2.0**-10)
    assert (err <= bound * (1 + 1e-6)).all()


def test_fp8_quantization_is_idempotent():
    torch.manual_seed(2)
    w = torch.randn(128, 128)
    wq, s = fp8.quantize_weight(w)
    wq2, s2 = fp8.quantize_weight(fp8.dequantize_weight(wq, s))
    assert torch.equal(wq.view(torch.uint8), wq2.view(torch.uint8))
    torch.testing.assert_close(s, s2, rtol=0, atol=0)


def test_fp8_activation_groups_are_per_token():
    x = torch.ones(3, 256)
    x[1, 130] = 100.0                                   # token 1, group 1
    xq, s = fp8.quantize_act(x)
    assert s.shape == (3, 2)
    assert s[1, 1] == pytest.approx(100 / 448)
    assert s[0, 1] == pytest.approx(1 / 448) and s[2, 1] == pytest.approx(1 / 448)
    torch.testing.assert_close(fp8.dequantize_act(xq, s), x, rtol=2**-4, atol=0)


def test_fp8_refuses_shapes_that_are_not_block_multiples():
    with pytest.raises(ValueError, match="multiple of the FP8 block size"):
        fp8.quantize_weight(torch.zeros(100, 128))
    with pytest.raises(ValueError, match="multiple of the FP8 block size"):
        fp8.quantize_act(torch.zeros(4, 200))


# --------------------------------------------------------------------------- NVFP4

def test_e2m1_rounding_is_nearest_even_and_saturating():
    v = torch.tensor([0.0, 0.24, 0.25, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.1, 7.0, 100.0,
                      -0.75, -5.0, -7.0])
    want = [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, 6.0,
            -1.0, -4.0, -6.0]
    codes = nvfp4._round_e2m1(v)
    grid = torch.tensor(nvfp4.E2M1_GRID)
    got = torch.where((codes & 8) != 0, -grid[(codes & 7).long()], grid[(codes & 7).long()])
    assert got.tolist() == want


def test_nvfp4_values_on_the_grid_survive_exactly():
    """With g = 1 and a block whose max is 6, the block scale is E4M3(6 / 6 * 1) = 1 exactly,
    so every grid value must come back unchanged."""
    grid = torch.tensor(nvfp4.E2M1_GRID)
    row = torch.cat([grid, -grid.flip(0)])              # 16 values: one block
    x = row[None, :].repeat(2, 2)                       # 2 rows x 32 columns
    packed, sf = nvfp4.quantize(x, torch.tensor(1.0))
    assert packed.shape == (2, 16) and sf.shape == (2, 2)
    assert sf.view(torch.float8_e4m3fn).float().eq(1.0).all()
    torch.testing.assert_close(nvfp4.dequantize(packed, sf, torch.tensor(1.0)), x, rtol=0, atol=0)


def test_nvfp4_nibble_order_low_nibble_is_the_even_element():
    x = torch.zeros(1, 16)
    x[0, 0], x[0, 1] = 1.0, 6.0                         # codes 2 (low) and 7 (high)
    packed, _ = nvfp4.quantize(x, nvfp4.global_scale(6.0))
    assert packed[0, 0].item() == 0x72


def test_nvfp4_error_is_bounded_by_half_a_grid_step():
    """Per element, after scaling into E2M1 units: error <= half of the widest gap around the
    value (gaps are 0.5 below 2, 1 between 2 and 4, 2 between 4 and 6), plus E4M3's rounding of
    the block scale (relative 2^-4), which can push a block's max slightly past 6 (saturation)."""
    torch.manual_seed(3)
    x = torch.randn(64, 256)
    g = nvfp4.global_scale(x.abs().max())
    packed, sf = nvfp4.quantize(x, g)
    deq = nvfp4.dequantize(packed, sf, g)
    scale = sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1) / g   # value of 1 E2M1 unit
    scaled = x.abs() / scale
    half_gap = torch.where(scaled < 2, 0.25, torch.where(scaled < 4, 0.5, 1.0))
    overflow = (scaled - 6).clamp(min=0)                 # saturated part, from scale rounding
    assert ((deq - x).abs() <= (half_gap + overflow) * scale * (1 + 1e-6)).all()
    assert (overflow <= 6 * 2**-4 * (1 + 1e-6)).all()


def test_nvfp4_swizzle_matches_the_128x4_formula():
    """Offset of scale (m, kb) in the tiled layout:
    ((m // 128) * (Kp / 4) + kb // 4) * 512 + (m % 32) * 16 + ((m % 128) // 32) * 4 + kb % 4.
    (The same formula was checked against FlashInfer's own layout on the GPU.)"""
    m, kb = 200, 10
    sf = torch.randint(0, 255, (m, kb), dtype=torch.uint8)
    sw = nvfp4.swizzle_128x4(sf)
    mp, kp = 256, 12
    assert sw.shape == (mp, kp)
    rows = torch.arange(m)[:, None]
    cols = torch.arange(kb)[None, :]
    off = ((rows // 128) * (kp // 4) + cols // 4) * 512 + (rows % 32) * 16 + ((rows % 128) // 32) * 4 + cols % 4
    assert torch.equal(sw.flatten()[off], sf)
    pad = torch.ones(mp * kp, dtype=torch.bool)
    pad[off.flatten()] = False
    assert (sw.flatten()[pad] == 0).all()                # padding is zero


def test_nvfp4_refuses_k_not_multiple_of_16():
    with pytest.raises(ValueError, match="multiple of the NVFP4 block size"):
        nvfp4.quantize(torch.zeros(2, 24), torch.tensor(1.0))


# --------------------------------------------------------------------------- the official checkpoint

def _fp8_pairs():
    bf16_dir, fp8_dir = ENGINE_DIR / "models" / "Qwen3-1.7B", ENGINE_DIR / "models" / "Qwen3-1.7B-FP8"
    if not (fp8_dir / "model.safetensors").exists() or not (bf16_dir / "config.json").exists():
        pytest.skip("Qwen3-1.7B and Qwen3-1.7B-FP8 must both be downloaded")
    return bf16_dir, fp8_dir


@pytest.mark.parametrize("name", ["model.layers.0.self_attn.q_proj", "model.layers.13.mlp.down_proj",
                                  "model.layers.27.mlp.gate_proj"])
def test_our_fp8_quantizer_reproduces_the_official_qwen_checkpoint(name):
    """With Qwen's recipe (bf16 arithmetic), our quantizer reproduces Qwen's FP8 file exactly:
    every FP8 byte and every (bf16-stored) scale. This pins the format down completely: block
    layout, scale = amax / 448, the meaning of weight_scale_inv (multiply to dequantize), and
    the rounding. With our default fp32 arithmetic ~3% of bytes differ by one E4M3 step."""
    from safetensors import safe_open
    bf16_dir, fp8_dir = _fp8_pairs()
    w = None
    for shard in sorted(bf16_dir.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as f:
            if f"{name}.weight" in f.keys():
                w = f.get_tensor(f"{name}.weight")
    with safe_open(fp8_dir / "model.safetensors", framework="pt") as f:
        q_off = f.get_tensor(f"{name}.weight")
        s_off = f.get_tensor(f"{name}.weight_scale_inv")
    assert q_off.dtype == torch.float8_e4m3fn and s_off.dtype == torch.bfloat16
    q, s = fp8.quantize_weight(w, compute_dtype=torch.bfloat16)
    assert torch.equal(q.view(torch.uint8), q_off.view(torch.uint8))
    assert torch.equal(s, s_off.float())
    q32, _ = fp8.quantize_weight(w)
    differ = (q32.view(torch.uint8) != q_off.view(torch.uint8)).float().mean().item()
    print(f"{name}: fp32 recipe differs on {differ:.2%} of bytes")
