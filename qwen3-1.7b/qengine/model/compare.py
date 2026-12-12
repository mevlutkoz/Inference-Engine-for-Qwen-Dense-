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


def run_ours(model_dir: str | Path, ids: torch.Tensor, dtype: torch.dtype) -> tuple[dict, int]:
    from qengine.model.qwen3 import build_model

    torch.cuda.reset_peak_memory_stats()
    model, _ = build_model(model_dir, "cuda", dtype)
    names = hooked_module_names(model.cfg)
    acts = _capture(model, names, lambda: model(ids.cuda()))
    return acts, _free(model)


def run_hf(model_dir: str | Path, ids: torch.Tensor, dtype: torch.dtype) -> tuple[dict, int]:
    from transformers import AutoModelForCausalLM

    torch.cuda.reset_peak_memory_stats()
    # Eager attention on purpose: same op sequence as ours (matmul, mask, fp32 softmax, matmul).
    # sdpa / flash kernels compute the same math in a different order.
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, attn_implementation="eager")
    assert model.config._attn_implementation == "eager"
    model = model.to("cuda").eval()
    names = hooked_module_names(Qwen3Config.from_model_dir(model_dir))
    with torch.no_grad():
        acts = _capture(model, names, lambda: model(ids[None].cuda(), use_cache=False))
    return acts, _free(model)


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
