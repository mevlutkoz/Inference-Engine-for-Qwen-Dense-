"""NVFP4: Blackwell's native 4-bit format (reference math, plain PyTorch).

Two-level scaling:

    x (M x K)  ->  codes: one 4-bit E2M1 value per element, packed two per byte  (M x K/2 uint8)
               ->  block scales: one E4M3 byte per 16 consecutive elements of a row (M x K/16)
               ->  global scale g: one fp32 per tensor

    x[m, k] ~= E2M1(code[m, k]) * E4M3(sf[m, k // 16]) / g

E2M1 (1 sign, 2 exponent, 1 mantissa bit) can only hold 0, 0.5, 1, 1.5, 2, 3, 4, 6 (and
their negatives). That is why the block is so small (16, vs FP8's 128): each block is scaled
so its largest value lands on 6, and 16 values share that choice. The block scale itself is
FP8 E4M3 (finer than MXFP4's power-of-two E8M0 scales: the main quality advantage of NVFP4).
E4M3 tops out at 448, so the global scale g = 448 * 6 / amax(tensor) keeps every block
scale (amax(block) / 6 * g <= 448) inside the E4M3 range.

The GEMM computes  y = alpha * sum(E2M1(a) * sf_a * E2M1(b) * sf_b)  with  alpha = 1 / (g_a * g_b).

Byte layout, as verified against FlashInfer on this GPU (2026-12-30):
- element 2i goes to the LOW nibble of byte i, element 2i+1 to the HIGH nibble;
- the sign is bit 3 of the nibble; magnitudes 0..7 index [0, .5, 1, 1.5, 2, 3, 4, 6];
- the GEMM wants block scales "swizzled" into 128x4 tiles (see swizzle_128x4).

Our quantizer follows the exact-math recipe (FlashInfer's DISABLE_FP4_QUANT_FAST_MATH branch,
which matches TransformerEngine): block scale = E4M3(amax(block) * (g / 6)), element scale =
1 / (fp32(block scale) * (1 / g)), then round-to-nearest-even onto the E2M1 grid, saturating
at +-6. FlashInfer's default runtime path uses approximate reciprocals instead, so its bytes
can differ from ours on values that sit exactly at a rounding boundary.
"""

import torch

BLOCK = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
# Magnitudes of the 8 positive E2M1 codes, in code order (code = index).
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def global_scale(amax: torch.Tensor | float) -> torch.Tensor:
    """g = 448 * 6 / amax: maps the tensor's largest value to the largest block scale x 6."""
    amax = torch.as_tensor(amax, dtype=torch.float32)
    return (E4M3_MAX * E2M1_MAX) / amax.clamp(min=1e-12)


def _round_e2m1(v: torch.Tensor) -> torch.Tensor:
    """fp32 values (already scaled) -> 4-bit codes (uint8 0..15), round-to-nearest-even, saturating.

    "Even" means the code with mantissa bit 0: a tie between 2 and 3 (value 2.5) goes to 2,
    a tie between 4 and 6 (value 5) goes to 4, a tie between 0 and 0.5 (0.25) goes to 0.
    """
    grid = torch.tensor(E2M1_GRID, device=v.device)
    mag = v.abs().clamp(max=E2M1_MAX)                       # satfinite: never overflow to inf
    dist = (mag[..., None] - grid).abs()
    nearest = dist == dist.amin(dim=-1, keepdim=True)        # 1 entry, or 2 on an exact tie
    even = torch.arange(8, device=v.device) % 2 == 0
    # Score 2 for "nearest", +1 for "and even": argmax picks the even code on a tie.
    code = (nearest.to(torch.int8) * 2 + (nearest & even).to(torch.int8)).argmax(dim=-1)
    sign = torch.signbit(v).to(torch.uint8) << 3
    return code.to(torch.uint8) | sign


def quantize(x: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x (M x K) with global scale g -> (packed codes uint8 M x K/2, block scales uint8 M x K/16).

    Block scales are returned in the plain row-major ("linear") layout; swizzle_128x4 converts
    them to what the GEMM kernel reads.
    """
    m, k = x.shape
    if k % BLOCK:
        raise ValueError(f"K={k} is not a multiple of the NVFP4 block size {BLOCK}")
    g = torch.as_tensor(g, dtype=torch.float32, device=x.device)
    blocks = x.float().reshape(m, k // BLOCK, BLOCK)
    vec_max = blocks.abs().amax(dim=2)
    # Same float operations, same order as the exact-math CUDA recipe:
    sf = vec_max * (g * (1.0 / E2M1_MAX))
    sf_fp8 = sf.clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    codes = _block_codes(blocks, vec_max, sf_fp8, g).reshape(m, k)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, sf_fp8.view(torch.uint8)


def _block_codes(blocks: torch.Tensor, vec_max: torch.Tensor, sf_fp8: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """E2M1 codes of fp32 blocks (M, K/16, 16) for given E4M3 block scales (M, K/16)."""
    sf_f = sf_fp8.float()
    # 1 / (sf * (1 / g)); a block whose scale rounded to 0 gets FLT_MAX like the CUDA code
    # (its values then saturate to +-6 times a zero scale = 0 after dequantization).
    out_scale = torch.where(
        vec_max != 0,
        torch.minimum(1.0 / (sf_f * (1.0 / g)), torch.tensor(torch.finfo(torch.float32).max, device=blocks.device)),
        torch.zeros_like(sf_f),
    )
    return _round_e2m1(blocks * out_scale[:, :, None])


def _codes_to_values(codes: torch.Tensor) -> torch.Tensor:
    grid = torch.tensor(E2M1_GRID, device=codes.device)
    vals = grid[(codes & 0x7).long()]
    return torch.where((codes & 0x8) != 0, -vals, vals)


# Block-scale multipliers tried by the scale search: below 1 the block max is clipped a little
# but the 15 other values get a finer grid; above 1 the grid is coarser but the max is not
# clipped. 1.0 is RTN's choice, so the search can never be worse than RTN on its objective.
SEARCH_RATIOS = tuple(round(0.70 + 0.025 * i, 3) for i in range(17))   # 0.70 .. 1.10


def quantize_scale_search(x: torch.Tensor, g: torch.Tensor, ratios=SEARCH_RATIOS,
                          weight: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Like quantize(), but each block's E4M3 scale is the candidate (RTN scale x ratio) with the
    smallest squared error sum_j weight_j (dequant_j - x_j)^2 over the block's 16 values.

    weight: optional per-column (K) importance, e.g. the calibration mean of input^2 (an error
    on a column the activations rarely use matters less). None = plain MSE.
    Same output format as quantize(): any E4M3 block scale is valid, the kernel only reads it.
    """
    m, k = x.shape
    if k % BLOCK:
        raise ValueError(f"K={k} is not a multiple of the NVFP4 block size {BLOCK}")
    if 1.0 not in ratios:
        raise ValueError("ratios must contain 1.0 (the RTN scale) so the search is never worse than RTN")
    g = torch.as_tensor(g, dtype=torch.float32, device=x.device)
    blocks = x.float().reshape(m, k // BLOCK, BLOCK)
    vec_max = blocks.abs().amax(dim=2)
    base = vec_max * (g * (1.0 / E2M1_MAX))
    wcol = None if weight is None else weight.float().to(x.device).reshape(1, k // BLOCK, BLOCK)
    best_err = best_sf = best_codes = None
    for r in sorted(ratios, key=lambda r: r != 1.0):          # RTN first: ties keep the RTN choice
        sf_fp8 = (base * r).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
        codes = _block_codes(blocks, vec_max, sf_fp8, g)
        deq = _codes_to_values(codes) * (sf_fp8.float() / g)[:, :, None]
        err = (deq - blocks) ** 2
        err = (err if wcol is None else err * wcol).sum(dim=2)
        if best_err is None:
            best_err, best_sf, best_codes = err, sf_fp8, codes
            continue
        better = err < best_err                                  # strict: equal error keeps the earlier
        best_err = torch.where(better, err, best_err)
        best_sf = torch.where(better, sf_fp8.view(torch.uint8), best_sf.view(torch.uint8)).view(torch.float8_e4m3fn)
        best_codes = torch.where(better[:, :, None], codes, best_codes)
        del codes, deq, err
    codes = best_codes.reshape(m, k)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, best_sf.view(torch.uint8)


def dequantize(packed: torch.Tensor, sf: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """(packed uint8 M x K/2, linear block scales uint8 M x K/16, g) -> fp32 M x K."""
    m, half_k = packed.shape
    k = half_k * 2
    grid = torch.tensor(E2M1_GRID, device=packed.device)
    codes = torch.empty(m, k, dtype=torch.uint8, device=packed.device)
    codes[:, 0::2] = packed & 0xF
    codes[:, 1::2] = packed >> 4
    vals = grid[(codes & 0x7).long()]
    vals = torch.where((codes & 0x8) != 0, -vals, vals)
    scale = sf.reshape(m, k // BLOCK).view(torch.float8_e4m3fn).float()
    g = torch.as_tensor(g, dtype=torch.float32, device=packed.device)
    return (vals.reshape(m, k // BLOCK, BLOCK) * scale[:, :, None]).reshape(m, k) / g


def swizzle_128x4(sf: torch.Tensor) -> torch.Tensor:
    """Linear block scales (M x K/16) -> the 128x4-tiled layout the FP4 tensor-core GEMM reads.

    The kernel loads scales for a 128-row x 64-column tile of the operand in one go: that is
    128 rows x 4 scale bytes. Inside the 512-byte tile, the bytes are ordered
    [row % 32][row // 32][column % 4], so 32 threads each fetch 16 contiguous bytes. Rows are
    padded to a multiple of 128 and scale columns to a multiple of 4 (padding = 0).
    Output shape: (M padded, K/16 padded), uint8.
    """
    m, kb = sf.shape
    mp, kp = -(-m // 128) * 128, -(-kb // 4) * 4
    padded = torch.zeros(mp, kp, dtype=torch.uint8, device=sf.device)
    padded[:m, :kb] = sf
    # (m_tile, 4 groups of 32 rows, 32 rows, k_tile, 4) -> (m_tile, k_tile, 32, 4 groups, 4)
    tiles = padded.reshape(mp // 128, 4, 32, kp // 4, 4).permute(0, 3, 2, 1, 4)
    return tiles.reshape(mp, kp)


def reference_gemm(a_packed, a_sf, a_g, b_packed, b_sf, b_g) -> torch.Tensor:
    """y = dequant(a) @ dequant(b)^T in fp32 (a: M x K activations, b: N x K weights)."""
    return dequantize(a_packed, a_sf, a_g) @ dequantize(b_packed, b_sf, b_g).T
