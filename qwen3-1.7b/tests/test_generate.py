"""50-token greedy generation vs HF generate (pitfalls 19, 24, 25).

Criterion (phase 1 plan, near-tie definition refined on 2026-12-15, see the plan): the generated
tokens are identical, or the first divergence is a near-tie, which needs BOTH:
  1. bf16: the reference's top-2 gap is within one bf16 step, and
  2. fp32 (HF, TF32 off) on the same prefix: the gap between the two competing tokens is smaller
     than the measured bf16 error at that position (max |bf16 - fp32| logit over the fp32 top-50
     tokens, for both bf16 sides). Then bf16 rounding noise alone can flip the choice.
A divergence that fails either condition fails the test.

Two HF references:
  * use_cache=False: computes exactly what our loop computes (full sequence every step).
  * use_cache=True (HF default): each step processes one token against cached K/V; same math,
    different matmul shapes, so bf16 rounding may differ. This is the comparison phase 2 will
    face, so we measure it now.
Models are loaded one after another (8 GB VRAM).
"""

import gc

import pytest
import torch
from transformers import AutoModelForCausalLM

from qengine.engine.naive_generate import greedy_generate
from qengine.model.compare import bf16_ulp, strict_fp32
from qengine.model.qwen3 import build_model
from qengine.tokenizer import Qwen3Tokenizer

MODEL = "models/Qwen3-1.7B"
N = 50


def _prompts(tok: Qwen3Tokenizer) -> dict[str, list[int]]:
    doc_ids = tok.encode(open("CLAUDE.md").read())[:950]
    doc = tok.decode(doc_ids)
    return {
        "one_token": tok.encode("The"),
        "chat_short": tok.encode_chat(
            [{"role": "user", "content": "Türkiye'nin başkenti neresidir? Kısaca açıkla."}], enable_thinking=False),
        "chat_thinking": tok.encode_chat([{"role": "user", "content": "What is a KV cache in LLM inference?"}]),
        "long_doc": tok.encode_chat(
            [{"role": "user", "content": doc + "\n\nSummarize the text above in three sentences."}],
            enable_thinking=False),
    }


def _free():
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def runs():
    tok = Qwen3Tokenizer(MODEL)
    prompts = _prompts(tok)

    torch.cuda.reset_peak_memory_stats()
    model, _ = build_model(MODEL, "cuda", torch.bfloat16)
    ours = {k: greedy_generate(model, p, N, tok.eos_token_ids, keep_logits=True) for k, p in prompts.items()}
    peak_ours = torch.cuda.max_memory_allocated()
    del model
    _free()

    hf_model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="eager")
    hf_model = hf_model.to("cuda").eval()
    hf = {}
    for use_cache in (False, True):
        for k, p in prompts.items():
            out = hf_model.generate(
                torch.tensor([p], device="cuda"), attention_mask=torch.ones(1, len(p), dtype=torch.long, device="cuda"),
                max_new_tokens=N, do_sample=False, temperature=None, top_p=None, top_k=None,
                use_cache=use_cache, eos_token_id=sorted(tok.eos_token_ids), pad_token_id=151643,
                return_dict_in_generate=True, output_logits=True,
            )
            gen = out.sequences[0, len(p):].tolist()
            hf[(k, use_cache)] = (gen, [l[0].float().cpu() for l in out.logits])
    del hf_model
    _free()
    print(f"\nprompt lengths: { {k: len(p) for k, p in prompts.items()} }, peak VRAM ours {peak_ours / 2**30:.2f} GiB")

    # fp32 confirmation of every divergence (pitfall 24): run HF in fp32 (TF32 off) on the common
    # prefix and measure the gap between the two competing tokens with ~7 digits of precision.
    fp32_gap = {}
    divergences = {}
    for (k, use_cache), (gen, ref_logits) in hf.items():
        first = _first_divergence(ours[k].tokens, gen)
        if first is not None:
            divergences[(k, use_cache)] = (
                prompts[k] + gen[:first], ours[k].tokens[first], gen[first],
                ours[k].step_logits[first], ref_logits[first],
            )
    if divergences:
        with strict_fp32():
            hf32 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
            hf32 = hf32.to("cuda").eval()
            with torch.no_grad():
                for key, (prefix, a, b, ours_bf16, ref_bf16) in divergences.items():
                    f32 = hf32(torch.tensor([prefix], device="cuda"), use_cache=False).logits[0, -1].float().cpu()
                    top = f32.topk(50).indices
                    noise = max((ours_bf16[top] - f32[top]).abs().max().item(),
                                (ref_bf16[top] - f32[top]).abs().max().item())
                    fp32_gap[key] = (f32[b] - f32[a]).item(), noise
            del hf32
            _free()
    return tok, prompts, ours, hf, fp32_gap


def _first_divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def _check(ours_tokens, ref_tokens, ref_logits, label, fp32=None):
    first = _first_divergence(ours_tokens, ref_tokens)
    if first is None:
        assert len(ours_tokens) == len(ref_tokens), f"{label}: same prefix, different length"
        print(f"{label}: identical ({len(ours_tokens)} tokens)")
        return
    top2 = ref_logits[first].topk(2).values
    gap, ulp = (top2[0] - top2[1]).item(), bf16_ulp(top2[0]).item()
    print(f"{label}: first divergence at step {first}: ours {ours_tokens[first]} vs ref {ref_tokens[first]}, "
          f"ref top-2 gap {gap:.4f}, bf16 step {ulp:.4f}")
    assert gap <= ulp, f"{label}: divergence at step {first} is not a near-tie"
    # In fp32 the two candidates must be closer than the bf16 error measured at this very
    # position: then which one wins is decided by bf16 rounding, not by a computation error.
    gap32, noise = fp32
    print(f"    fp32: logit(ref) - logit(ours) = {gap32:+.4f}, measured bf16 error {noise:.4f}")
    assert abs(gap32) <= noise, f"{label}: fp32 gap larger than bf16 error, not a near-tie"


@pytest.mark.parametrize("prompt", ["one_token", "chat_short", "chat_thinking", "long_doc"])
def test_matches_hf_without_cache(runs, prompt):
    _, _, ours, hf, fp32 = runs
    gen, logits = hf[(prompt, False)]
    _check(ours[prompt].tokens, gen, logits, f"{prompt} vs HF no-cache", fp32.get((prompt, False)))


@pytest.mark.parametrize("prompt", ["one_token", "chat_short", "chat_thinking", "long_doc"])
def test_matches_hf_with_cache(runs, prompt):
    _, _, ours, hf, fp32 = runs
    gen, logits = hf[(prompt, True)]
    _check(ours[prompt].tokens, gen, logits, f"{prompt} vs HF cached", fp32.get((prompt, True)))


def test_runs_are_long_enough(runs):
    tok, prompts, ours, _, _ = runs
    assert len(prompts["one_token"]) == 1
    assert 900 <= len(prompts["long_doc"]) <= 1100
    # At least one prompt must reach the full 50 tokens without stopping.
    assert any(len(r.tokens) == N for r in ours.values())
    for k, r in ours.items():
        print(f"{k}: {len(r.tokens)} tokens, eos={r.stopped_on_eos}: {tok.decode(r.tokens)!r}")


def test_stops_on_either_eos():
    # Pitfall 19: a fake model that emits <|endoftext|> must stop the loop, not only <|im_end|>.
    class Fake(torch.nn.Module):
        def __init__(self, token):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1, device="cuda"))
            self.token = token

        def forward(self, ids, last_only=False):
            logits = torch.zeros(1, 151936, device="cuda")
            logits[0, self.token] = 1.0
            return logits

    for eos in (151645, 151643):
        r = greedy_generate(Fake(eos), [1, 2, 3], 10, frozenset({151645, 151643}))
        assert r.tokens == [eos] and r.stopped_on_eos
    r = greedy_generate(Fake(42), [1, 2, 3], 10, frozenset({151645, 151643}))
    assert len(r.tokens) == 10 and not r.stopped_on_eos
