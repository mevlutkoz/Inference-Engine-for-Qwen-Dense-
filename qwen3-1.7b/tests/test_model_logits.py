"""Full-model comparison against HF transformers (pitfalls 21-25).

Tolerances are the ones fixed in docs/phase-1-plan.md before any result was seen:
  * 0.6B fp32 (TF32 off): per-layer max abs diff <= 1e-4 x layer max; logits max abs diff
    <= 1e-3; argmax identical at every position.
  * 1.7B bf16: argmax identical at every position, except positions proven to be near-ties
    (reference top-2 gap within one bf16 step); max abs logit diff is reported.
Each model is loaded ONCE per side, runs all prompt lengths, results go to the CPU and the
model is freed before the other side loads (8 GB VRAM: 1.7B in fp32 would not fit twice).
"""

import pytest
import torch
from tokenizers import Tokenizer

from qengine.model.compare import argmax_mismatches, diff_rows, run_hf, run_ours, strict_fp32

TEXT = "The capital of France is Paris. Türkiye'nin başkenti Ankara'dır, en kalabalık şehri ise İstanbul."
LENGTHS = ["one", "short", "long"]
VRAM_LIMIT = 8 * 2**30


def _prompts(model_dir):
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    short = torch.tensor(tok.encode(TEXT).ids)
    g = torch.Generator().manual_seed(0)
    long = torch.randint(0, 151643, (1000,), generator=g)  # ordinary tokens only
    return {"one": short[:1], "short": short, "long": long}  # pitfall 25: 1 / ~20 / 1000


def _run_both(model_dir, dtype):
    prompts = _prompts(model_dir)
    ids_list = [prompts[k] for k in LENGTHS]
    ours, peak_ours = run_ours(model_dir, ids_list, dtype)
    ref, peak_hf = run_hf(model_dir, ids_list, dtype)  # eager attention (pitfall 21), see run_hf
    print(f"\n{model_dir} {dtype}: lengths {[len(i) for i in ids_list]}, "
          f"peak VRAM ours {peak_ours / 2**30:.2f} GiB, HF {peak_hf / 2**30:.2f} GiB")
    assert peak_ours < VRAM_LIMIT and peak_hf < VRAM_LIMIT  # pitfall 23
    return dict(zip(LENGTHS, ours)), dict(zip(LENGTHS, ref))


@pytest.fixture(scope="module")
def fp32_0_6b():
    with strict_fp32():  # pitfall 22: asserts TF32 is off inside
        return _run_both("models/Qwen3-0.6B", torch.float32)


@pytest.fixture(scope="module")
def bf16_1_7b():
    return _run_both("models/Qwen3-1.7B", torch.bfloat16)


def test_short_prompt_is_about_20_tokens():
    n = len(_prompts("models/Qwen3-0.6B")["short"])
    assert 15 <= n <= 40, n


@pytest.mark.parametrize("length", LENGTHS)
def test_fp32_every_layer_within_tolerance(fp32_0_6b, length):
    ours, ref = fp32_0_6b
    rows = diff_rows(ours[length], ref[length])
    worst = max(rows, key=lambda r: r.rel)
    print(f"[{length}] worst layer {worst.name}: rel {worst.rel:.2e}")
    for r in rows:
        assert r.rel <= 1e-4, f"{r.name}: rel {r.rel:.3e}"


@pytest.mark.parametrize("length", LENGTHS)
def test_fp32_logits(fp32_0_6b, length):
    ours, ref = fp32_0_6b
    a, b = ours[length]["lm_head"], ref[length]["lm_head"]
    diff = (a - b).abs().max().item()
    print(f"[{length}] fp32 logits max abs diff {diff:.3e}")
    assert diff <= 1e-3
    assert torch.equal(a.argmax(-1), b.argmax(-1))


@pytest.mark.parametrize("length", LENGTHS)
def test_bf16_argmax(bf16_1_7b, length):
    ours, ref = bf16_1_7b
    a, b = ours[length]["lm_head"], ref[length]["lm_head"]
    print(f"[{length}] bf16 logits max abs diff {(a - b).abs().max().item():.3e}")
    mism = argmax_mismatches(a, b)
    for m in mism:
        print(f"  argmax differs at {m.position}: ours {m.ours} ref {m.ref}, "
              f"gap {m.ref_gap:.3e}, bf16 step {m.ulp:.3e}, near-tie={m.near_tie}")
    assert all(m.near_tie for m in mism), "argmax differs at a position that is not a near-tie"


def test_near_tie_detection_on_synthetic_logits():
    # The real runs above are bit-identical, so the near-tie code path is exercised here.
    from qengine.model.compare import bf16_ulp

    assert bf16_ulp(torch.tensor(20.0)).item() == 0.125  # 20 is in [16, 32): step 16/128
    assert bf16_ulp(torch.tensor(1.0)).item() == 2.0**-7
    ref = torch.zeros(3, 5)
    ours = torch.zeros(3, 5)
    ref[0, 1], ours[0, 1] = 20.0, 20.0                    # same argmax
    ref[1, 2], ref[1, 3], ours[1, 3] = 20.125, 20.0, 21.0  # gap 0.125 = one step -> near-tie
    ref[2, 0], ref[2, 4], ours[2, 4] = 20.0, 19.0, 21.0    # gap 1.0 = 8 steps -> real mismatch
    m = argmax_mismatches(ours, ref)
    assert [x.position for x in m] == [1, 2]
    assert m[0].near_tie and not m[1].near_tie
