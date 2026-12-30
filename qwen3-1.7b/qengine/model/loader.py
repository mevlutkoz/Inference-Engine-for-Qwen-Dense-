"""Strict safetensors -> nn.Module weight loader.

Design:
  * safetensors files are opened with `safe_open`, which memory-maps the file (mmap): the OS
    pages bytes in on demand, so we never hold a full copy of the checkpoint in RAM.
  * Tensors are moved one at a time to the parameter's device in the FILE dtype, then copied
    into the parameter (`param.copy_`), which casts on the GPU if the dtypes differ. So a bf16
    model never sees an fp32 copy of any weight, and peak extra memory is one tensor.
  * Names are matched strictly, in both directions: a file tensor with no parameter, or a
    parameter with no file tensor, raises. A silently skipped tensor would leave a randomly
    initialized weight in the model: it runs, but produces garbage.
  * Tied embeddings: if the model ties lm_head to embed_tokens, the two names point to ONE
    parameter (named_parameters() lists it once, under the embedding name). The checkpoint may
    still store lm_head.weight (Qwen3 does, as an exact copy); we verify it equals the embedding
    instead of loading it, so a checkpoint that is NOT really tied cannot slip through.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

EMBED_NAME = "model.embed_tokens.weight"
LM_HEAD_NAME = "lm_head.weight"


class WeightLoadError(RuntimeError):
    """The checkpoint and the model do not match exactly."""


@dataclass
class LoadReport:
    num_tensors: int
    num_bytes_file: int
    seconds: float
    tied_lm_head_checked: bool


def checkpoint_files(model_dir: str | Path) -> dict[str, Path]:
    """Map every tensor name to the .safetensors file that holds it."""
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        return {name: model_dir / fname for name, fname in weight_map.items()}
    single = model_dir / "model.safetensors"
    if not single.exists():
        raise WeightLoadError(f"no model.safetensors or index in {model_dir}")
    with safe_open(single, framework="pt") as f:
        return {name: single for name in f.keys()}


def _is_tied(model: nn.Module) -> bool:
    params = dict(model.named_parameters(remove_duplicate=False))
    if LM_HEAD_NAME not in params:
        return False
    return params[LM_HEAD_NAME] is params[EMBED_NAME]


@torch.no_grad()
def load_weights(model: nn.Module, model_dir: str | Path, tie_word_embeddings: bool) -> LoadReport:
    """Fill every parameter of `model` from the checkpoint in `model_dir`, strictly."""
    t0 = time.perf_counter()
    tied = _is_tied(model)
    if tied != tie_word_embeddings:
        # The model object and config.json must agree; otherwise lm_head would be either a
        # wrongly shared matrix or a separate matrix the loader never fills.
        raise WeightLoadError(
            f"config says tie_word_embeddings={tie_word_embeddings} but the model is "
            f"{'tied' if tied else 'untied'}"
        )

    # remove_duplicate=True (the default): a tied parameter appears once, as EMBED_NAME.
    params = dict(model.named_parameters())
    # Buffers that are part of the state (persistent) would need loading too; ours (e.g. RoPE
    # cos/sin tables) are recomputed, so they must be registered with persistent=False.
    persistent = [n for n, _ in model.named_buffers() if not _is_non_persistent(model, n)]
    if persistent:
        raise WeightLoadError(f"model has persistent buffers the loader does not fill: {persistent}")

    # Where each checkpoint tensor goes: name -> (parameter name, first row). Identity unless the
    # model packs several checkpoint tensors into one parameter (fused qkv_proj / gate_up_proj):
    #   q_proj.weight -> (qkv_proj.weight, 0), k_proj.weight -> (qkv_proj.weight, q_size), ...
    mapping: dict[str, tuple[str, int]] = (
        model.checkpoint_map() if hasattr(model, "checkpoint_map") else {n: (n, 0) for n in params}
    )
    unknown = sorted({p for p, _ in mapping.values()} - set(params))
    if unknown:
        raise WeightLoadError(f"checkpoint_map targets unknown parameters: {unknown[:5]}")

    files = checkpoint_files(model_dir)
    file_names = set(files)
    expected = set(mapping)
    # When tied, lm_head.weight in the file is allowed but handled separately.
    extra_tied = {LM_HEAD_NAME} if tied and LM_HEAD_NAME in file_names else set()

    missing = sorted(expected - file_names)
    unexpected = sorted(file_names - expected - extra_tied)
    if missing or unexpected:
        raise WeightLoadError(
            f"name mismatch: missing in checkpoint={missing[:10]} (total {len(missing)}), "
            f"unexpected in checkpoint={unexpected[:10]} (total {len(unexpected)})"
        )

    # Group names by file so each file is opened once.
    by_file: dict[Path, list[str]] = {}
    for name in sorted(expected):
        by_file.setdefault(files[name], []).append(name)

    num_bytes = 0
    filled: dict[str, list[tuple[int, int]]] = {n: [] for n, p in params.items() if p.dim() > 0}  # row ranges
    scalars: dict[str, torch.Tensor] = {}  # 0-dim parameters: the value loaded (CPU)
    for path, names in by_file.items():
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in names:
                pname, row0 = mapping[name]
                param = params[pname]
                src = f.get_tensor(name)  # mmap-backed CPU tensor, file dtype
                if src.dim() == 0 or param.dim() == 0:
                    # A scalar (NVFP4's weight_scale_2 / input_scale, phase 6). The pieces of a
                    # fused projection all map to the ONE scalar of the fused GEMM: the first
                    # one sets it, every other must be equal (else one alpha cannot be right).
                    if src.dim() != param.dim() or src.dtype != param.dtype:
                        raise WeightLoadError(f"{name}: {src.dtype} {tuple(src.shape)} cannot go into "
                                              f"{pname} {param.dtype} {tuple(param.shape)}")
                    if pname in scalars:
                        if not torch.equal(scalars[pname], src):
                            raise WeightLoadError(f"{name} = {src.item()!r} differs from {scalars[pname].item()!r} "
                                                  f"of another piece of the fused {pname}")
                    else:
                        param.copy_(src)
                        scalars[pname] = src.clone()
                    num_bytes += src.element_size()
                    continue
                rows = src.shape[0]
                if tuple(src.shape[1:]) != tuple(param.shape[1:]) or row0 + rows > param.shape[0]:
                    raise WeightLoadError(
                        f"{name}: shape {tuple(src.shape)} at row {row0} does not fit "
                        f"{pname} {tuple(param.shape)}"
                    )
                fp8 = (src.dtype == torch.float8_e4m3fn, param.dtype == torch.float8_e4m3fn)
                if fp8[0] != fp8[1]:
                    # A cast between FP8 and another dtype is a quantization (or dequantization)
                    # without scales: it would load garbage that still "runs".
                    raise WeightLoadError(f"{name}: file dtype {src.dtype} cannot go into {pname} ({param.dtype})")
                dst = param[row0 : row0 + rows]  # a view: writes land in the parameter
                if src.dtype == param.dtype:
                    # Direct host -> device copy into the parameter: no temporary GPU tensor.
                    dst.copy_(src)
                else:
                    # fp32 test mode: move in the file dtype (2 bytes/elem over PCIe), cast on
                    # the GPU. Costs one temporary tensor, only in this mode.
                    dst.copy_(src.to(param.device))
                filled[pname].append((row0, row0 + rows))
                num_bytes += src.numel() * src.element_size()

    # Every row of every parameter written exactly once: no gap (random rows left) and no
    # overlap (two checkpoint tensors fighting over the same rows).
    for pname, ranges in filled.items():
        ranges.sort()
        pos = 0
        for a, b in ranges:
            if a != pos:
                raise WeightLoadError(f"{pname}: rows {pos}..{a} {'overlap' if a < pos else 'not loaded'}")
            pos = b
        if pos != params[pname].shape[0]:
            raise WeightLoadError(f"{pname}: rows {pos}..{params[pname].shape[0]} not loaded")

    missing = sorted(n for n, p in params.items() if p.dim() == 0 and n not in scalars)
    if missing:
        raise WeightLoadError(f"scalar parameters not loaded: {missing[:5]}")

    tied_checked = False
    if extra_tied:
        with safe_open(files[LM_HEAD_NAME], framework="pt", device="cpu") as f:
            lm_head = f.get_tensor(LM_HEAD_NAME)
        embed = params[EMBED_NAME]
        # Compare in row chunks: a whole-matrix copy plus torch.equal's temporary bool mask
        # would cost 0.87 GiB extra peak VRAM on Qwen3-1.7B (measured).
        if not _equal_in_chunks(lm_head, embed):
            raise WeightLoadError(
                "model is tied but the checkpoint's lm_head.weight differs from embed_tokens"
            )
        tied_checked = True

    if any(p.device.type == "cuda" for p in params.values()):
        torch.cuda.synchronize()
    return LoadReport(
        num_tensors=len(expected),
        num_bytes_file=num_bytes,
        seconds=time.perf_counter() - t0,
        tied_lm_head_checked=tied_checked,
    )


def _is_non_persistent(model: nn.Module, full_name: str) -> bool:
    module_path, _, buf = full_name.rpartition(".")
    mod = model.get_submodule(module_path) if module_path else model
    return buf in mod._non_persistent_buffers_set


def _equal_in_chunks(cpu_tensor: torch.Tensor, param: torch.Tensor, rows: int = 8192) -> bool:
    for start in range(0, cpu_tensor.shape[0], rows):
        chunk = cpu_tensor[start : start + rows].to(param.device, param.dtype)
        if not torch.equal(chunk, param[start : start + rows]):
            return False
    return True
