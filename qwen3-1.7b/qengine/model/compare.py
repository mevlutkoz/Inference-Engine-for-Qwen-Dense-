"""Layer-by-layer comparison of our model against HF transformers.

Both models are run on the same token ids; forward hooks record the output of the embedding,
every decoder layer, the final norm and the LM head. Results are moved to the CPU in fp32 and
each model is freed before the next one loads, so even 1.7B fits in 8 GB.

    ids ─> [embed] ─> [layer 0] ─> ... ─> [layer 27] ─> [norm] ─> [lm_head] ─> logits
             ▲            ▲                    ▲            ▲          ▲
           hook         hook                 hook         hook       hook   (same names on both)

The first row where the difference jumps shows where the bug is.
"""

from __future__ import annotations

import contextlib
import gc
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from qengine.config import Qwen3Config


@contextlib.contextmanager
def strict_fp32():
    """Disable TF32 (a 10-bit-mantissa shortcut for fp32 matmuls) so fp32 really means fp32.

    With TF32 on, fp32 matmuls round inputs to ~3 decimal digits and the fp32 comparison
    would measure TF32 noise instead of our bugs.
    """
    m, c = torch.backends.cuda.matmul, torch.backends.cudnn
    old = (m.fp32_precision, c.fp32_precision)
    m.fp32_precision = "ieee"
    c.fp32_precision = "ieee"
    try:
        # Only the new fp32_precision API is used: torch refuses to read the legacy allow_tf32
        # flags once the new API has been set (mixing the two is an error).
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
        assert torch.backends.cudnn.fp32_precision == "ieee"
        yield
    finally:
        m.fp32_precision, c.fp32_precision = old


def hooked_module_names(cfg: Qwen3Config) -> list[str]:
    return (
        ["model.embed_tokens"]
        + [f"model.layers.{i}" for i in range(cfg.num_hidden_layers)]
        + ["model.norm", "lm_head"]
    )


def _capture(model: nn.Module, names: list[str], run) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    handles = []
    for name in names:
        def hook(_mod, _inp, output, name=name):
            t = output[0] if isinstance(output, tuple) else output
            # HF tensors are [1, T, ...]; ours are [T, ...].
            out[name] = t.reshape(-1, t.shape[-1]).float().cpu()
        handles.append(model.get_submodule(name).register_forward_hook(hook))
    try:
        run()
    finally:
        for h in handles:
            h.remove()
    return out


def _free(model) -> int:
    peak = torch.cuda.max_memory_allocated()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return peak


def run_ours(model_dir: str | Path, ids_list: list[torch.Tensor], dtype: torch.dtype) -> tuple[list[dict], int]:
    """Load our model once, run every id sequence, return per-run activations and peak VRAM."""
    from qengine.model.qwen3 import build_model

    torch.cuda.reset_peak_memory_stats()
    model, _ = build_model(model_dir, "cuda", dtype)
    names = hooked_module_names(model.cfg)
    runs = [_capture(model, names, lambda ids=ids: model(ids.cuda())) for ids in ids_list]
    return runs, _free(model)


def run_hf(model_dir: str | Path, ids_list: list[torch.Tensor], dtype: torch.dtype) -> tuple[list[dict], int]:
    from transformers import AutoModelForCausalLM

    torch.cuda.reset_peak_memory_stats()
    # Eager attention on purpose: same op sequence as ours (matmul, mask, fp32 softmax, matmul).
    # sdpa / flash kernels compute the same math in a different order.
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager")
    assert model.config._attn_implementation == "eager"
    model = model.to("cuda").eval()
    names = hooked_module_names(Qwen3Config.from_model_dir(model_dir))
    with torch.no_grad():
        runs = [
            _capture(model, names, lambda ids=ids: model(ids[None].cuda(), use_cache=False))
            for ids in ids_list
        ]
    return runs, _free(model)


@dataclass
class Row:
    name: str
    max_abs_diff: float
    max_abs_ref: float

    @property
    def rel(self) -> float:
        """Max abs diff relative to the largest value in that layer (scale-free)."""
        return self.max_abs_diff / self.max_abs_ref if self.max_abs_ref else float("inf")


def diff_rows(ours: dict, ref: dict) -> list[Row]:
    rows = []
    for name in ref:
        a, b = ours[name], ref[name]
        assert a.shape == b.shape, (name, a.shape, b.shape)
        rows.append(Row(name, (a - b).abs().max().item(), b.abs().max().item()))
    return rows


def format_rows(rows: list[Row]) -> str:
    lines = [f"{'module':<22} {'max|ours-hf|':>14} {'max|hf|':>12} {'rel':>10}"]
    for r in rows:
        lines.append(f"{r.name:<22} {r.max_abs_diff:>14.3e} {r.max_abs_ref:>12.3e} {r.rel:>10.2e}")
    return "\n".join(lines)


def bf16_ulp(x: torch.Tensor) -> torch.Tensor:
    """Spacing between neighbouring bf16 values at magnitude |x| (bf16 has 8 significant bits)."""
    exp = torch.floor(torch.log2(x.abs().clamp_min(2.0**-126)))
    return torch.pow(2.0, exp - 7)


@dataclass
class ArgmaxMismatch:
    position: int
    ours: int
    ref: int
    ref_gap: float  # top-1 minus top-2 logit of the reference at this position
    ulp: float      # bf16 resolution at the top-1 logit's magnitude

    @property
    def near_tie(self) -> bool:
        # The two best tokens are at most one bf16 step apart: rounding alone can swap them.
        return self.ref_gap <= self.ulp


def argmax_mismatches(ours_logits: torch.Tensor, ref_logits: torch.Tensor) -> list[ArgmaxMismatch]:
    """Every position where the greedy token differs, with the reference's top-2 gap."""
    a, b = ours_logits.argmax(-1), ref_logits.argmax(-1)
    out = []
    for pos in torch.nonzero(a != b).flatten().tolist():
        top2 = ref_logits[pos].topk(2).values
        out.append(ArgmaxMismatch(
            pos, int(a[pos]), int(b[pos]),
            (top2[0] - top2[1]).item(), bf16_ulp(top2[0]).item(),
        ))
    return out


# ---------------- greedy divergence analysis (phase 1 near-tie rule) ----------------

def first_divergence(a: list[int], b: list[int]) -> int | None:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def hf_fp32_last_logits(model_dir: str | Path, prefixes: list[list[int]]) -> list[torch.Tensor]:
    """Last-position logits of each prefix from HF in fp32 (TF32 off), loaded alone (1.7B fp32
    = 6.4 GiB, so nothing else may be on the GPU)."""
    from transformers import AutoModelForCausalLM

    out = []
    with strict_fp32():
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
        model = model.to("cuda").eval()
        with torch.no_grad():
            for p in prefixes:
                out.append(model(torch.tensor([p], device="cuda"), use_cache=False).logits[0, -1].float().cpu())
    _free(model)
    return out


def hf_fp32_topk_all_positions(model_dir: str | Path, ids: list[int], k: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
    """HF fp32 (TF32 off) logits at EVERY position of `ids`, reduced to the top-k token ids and
    their logits ([T, k] each, on the GPU). The LM head runs in chunks: full fp32 logits of
    1000 positions would be 0.6 GB on top of the 6.4 GiB model."""
    from transformers import AutoModelForCausalLM

    with strict_fp32():
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
        model = model.to("cuda").eval()
        with torch.no_grad():
            hidden = model.model(torch.tensor([ids], device="cuda"), use_cache=False).last_hidden_state[0]
            parts = [model.lm_head(c).topk(k, dim=-1) for c in hidden.split(128)]
            values = torch.cat([p.values for p in parts])
            indices = torch.cat([p.indices for p in parts])
    del hidden, parts
    _free(model)
    return indices, values


def per_position_error(logits: torch.Tensor, top_idx: torch.Tensor, top_val: torch.Tensor) -> torch.Tensor:
    """[T]: max |logit - fp32 logit| over the fp32 top-k tokens of each position."""
    return (logits.float().gather(1, top_idx) - top_val).abs().max(-1).values


@dataclass
class NearTieVerdict:
    step: int
    ours: int
    ref: int
    bf16_gap: float     # reference top-2 gap (bf16)
    bf16_step: float    # bf16 resolution there
    fp32_gap: float     # fp32 logit(ref) - logit(ours)
    ours_error: float   # max |ours - fp32| over the fp32 top-50 tokens
    ref_error: float    # max |ref - fp32| over the fp32 top-50 tokens
    rule: str = "phase1"

    @property
    def bf16_error(self) -> float:
        """Phase 1 rule's error budget: the measured bf16 error of either side."""
        return max(self.ours_error, self.ref_error)

    @property
    def ok(self) -> bool:
        if self.rule == "phase1":
            return self.bf16_gap <= self.bf16_step and abs(self.fp32_gap) <= self.bf16_error
        # "engine" rule (phase 2 change log, sub-steps 5a/5b): for kernels that round differently
        # from HF (fused norms), the reference's top-2 gap may exceed one bf16 step. Accepted
        # if fp32 says the two tokens are closer than the REFERENCE's own bf16 noise here: bf16
        # HF picking its token was itself luck. The budget never comes from our side, so a
        # buggy engine cannot widen it. That the engine is not noisier than the reference is
        # checked over ~1000 positions in test_kv_cache.py (a single position is a coin flip).
        if self.rule == "engine":
            return abs(self.fp32_gap) <= self.ref_error
        # "same_engine" rule (phase 3 change log, sub-step 2): both sides are runs of the SAME
        # engine that differ only in batch composition (cuBLAS picks other kernels for other
        # batch sizes, so roundings differ). Neither side is the trusted one, so the budget is
        # the bf16 error of either side, as in the phase 1 rule but without its one-step limit
        # on the gap (fused kernels, see "engine"). A bug in the batched path that inflates its
        # error is caught by the batched teacher-forced accuracy tests (prefill and decode:
        # mean error not above the phase 1 reference's), not here.
        return abs(self.fp32_gap) <= self.bf16_error

    def __str__(self) -> str:
        return (f"step {self.step}: ours {self.ours} vs ref {self.ref}; bf16 gap {self.bf16_gap:.4f} "
                f"(step {self.bf16_step:.4f}); fp32 gap {self.fp32_gap:+.4f}; bf16 error ours "
                f"{self.ours_error:.4f} ref {self.ref_error:.4f} [{self.rule} rule] "
                f"-> {'near-tie' if self.ok else 'NOT a near-tie'}")


def near_tie_verdict(step, ours_tok, ref_tok, ours_logits, ref_logits, fp32_logits, rule="phase1") -> NearTieVerdict:
    """phase1 rule: (1) reference bf16 top-2 gap within one bf16 step AND (2) fp32 gap between
    the two competing tokens below the bf16 error measured at this position.
    engine and same_engine rules: see NearTieVerdict.ok."""
    assert rule in ("phase1", "engine", "same_engine")
    top2 = ref_logits.topk(2).values
    top = fp32_logits.topk(50).indices
    ours_err = (ours_logits[top] - fp32_logits[top]).abs().max().item()
    ref_err = (ref_logits[top] - fp32_logits[top]).abs().max().item()
    return NearTieVerdict(step, ours_tok, ref_tok, (top2[0] - top2[1]).item(), bf16_ulp(top2[0]).item(),
                          (fp32_logits[ref_tok] - fp32_logits[ours_tok]).item(), ours_err, ref_err, rule)
