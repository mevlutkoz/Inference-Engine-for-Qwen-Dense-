"""Our own NVFP4 quantizer: bf16 checkpoint -> NVFP4 checkpoint in NVIDIA ModelOpt's format (phase 6).

The usual flow (ModelOpt, llm-compressor): quantize once, offline, write a checkpoint; the engine
only loads it. Writing ModelOpt's format means our loader also reads NVIDIA's published NVFP4
checkpoints. Per linear layer of a decoder block:

    weight          uint8 [N, K/2]          two E2M1 codes per byte, low nibble = even element
    weight_scale    float8_e4m3fn [N, K/16]  one scale per 16 consecutive weights of a row
    weight_scale_2  fp32 scalar             1 / g_w: the weight's global scale, amax_w / (6 * 448)
    input_scale     fp32 scalar             1 / g_in: the activation's STATIC global scale,
                                            amax_in / (6 * 448), from calibration

    w ~= e2m1 * weight_scale * weight_scale_2        GEMM alpha = input_scale * weight_scale_2

Why static activation scales: the dynamic alternative (amax of every activation at run time) was
measured at 8.14 vs 6.74 ms per Qwen3-4B decode step (+21%); ModelOpt and llm-compressor's
"tensor_group" NVFP4 both calibrate the activation global scale and compute only the 16-element
block scales at run time.

Layers that our engine fuses (q/k/v, gate/up) share their weight_scale_2 and input_scale, as in
ModelOpt's export: one fused GEMM has one alpha. Quantizing each shard with the shared g is the
same as quantizing the fused matrix (blocks run along K, inside one row).

Exactness detail: the file stores s = fp32(amax / 2688); the engine computes g = 1 / s. The
quantizer uses that same g = 1 / s (not 2688 / amax, which can differ by one rounding), so the
engine's scales reproduce the quantizer's exactly.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from qengine.quant import nvfp4

SCALE_DEN = nvfp4.E4M3_MAX * nvfp4.E2M1_MAX  # 448 * 6 = 2688
GROUPS = {  # what our engine fuses; members share weight_scale_2 and input_scale
    "self_attn": [["q_proj", "k_proj", "v_proj"], ["o_proj"]],
    "mlp": [["gate_proj", "up_proj"], ["down_proj"]],
}
LINEARS = [f"{blk}.{m}" for blk, groups in GROUPS.items() for g in groups for m in g]


def scale_of(amax: float) -> torch.Tensor:
    """The stored fp32 global scale (ModelOpt's weight_scale_2 / input_scale) of an amax."""
    return torch.tensor(max(float(amax), 1e-12) / SCALE_DEN, dtype=torch.float32)


def g_of(scale: torch.Tensor) -> torch.Tensor:
    """The quantization global scale g from a stored scale: exactly what the engine computes."""
    return (1.0 / scale.float()).reshape(())


# ----------------------------------------------------------------------- calibration (CPU, HF)

@torch.no_grad()
def calibrate(model_dir: str | Path, sequences: list[list[int]], threads: int = 16
              ) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Per decoder linear over the calibration sequences: the largest |input| (-> input_scale)
    and the mean input^2 per input channel (the column importance of scale_search="act").

    Runs HF transformers in bf16 on the CPU: independent of our engine, and the bf16 Qwen3-4B
    (8 GB) does not fit next to anything on the 8 GB GPU but fits in RAM."""
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(threads)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=None,
                                                 attn_implementation="sdpa").eval()
    amax: dict[str, float] = {}
    sq: dict[str, list] = {}                                     # name -> [sum of x^2 per channel, rows]

    def hook(name):
        def pre(_mod, args):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            amax[name] = max(amax.get(name, 0.0), x.abs().amax().item())
            acc = sq.setdefault(name, [torch.zeros(x.shape[-1], dtype=torch.float64), 0])
            acc[0] += (x.double() ** 2).sum(0)
            acc[1] += x.shape[0]
        return pre

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and ".layers." in n]
    for ids in sequences:
        model(torch.tensor([ids]), use_cache=False)
    for h in handles:
        h.remove()
    del model
    return amax, {n: (t / rows).float() for n, (t, rows) in sq.items()}


def wikitext_sequences(parquet: str | Path, tokenizer_dir: str | Path, n_seq: int, seq_len: int) -> list[list[int]]:
    """The first n_seq x seq_len tokens of a WikiText-2 split (joined rows), cut into sequences."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    text = "".join(pq.read_table(parquet).column("text").to_pylist())
    ids = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json")).encode(text).ids
    if len(ids) < n_seq * seq_len:
        raise ValueError(f"only {len(ids)} tokens, need {n_seq * seq_len}")
    return [ids[i * seq_len:(i + 1) * seq_len] for i in range(n_seq)]


# ----------------------------------------------------------------------------- quantization

def quantize_group(weights: list[torch.Tensor], input_amax: float, scale_search: str | None = None,
                   input_sq: torch.Tensor | None = None) -> list[dict[str, torch.Tensor]]:
    """Quantize the members of one fused group with a shared weight and input global scale.

    scale_search: None = RTN (block max -> 6); "mse" = per-block search for the smallest
    squared weight error; "act" = the same error weighted by the mean input^2 per column."""
    if scale_search not in (None, "mse", "act"):
        raise ValueError(f"scale_search={scale_search!r}")
    if scale_search == "act" and input_sq is None:
        raise ValueError('scale_search="act" needs input_sq from calibration')
    s_w = scale_of(max(w.float().abs().max().item() for w in weights))
    s_in = scale_of(input_amax)
    g = g_of(s_w).to(weights[0].device)
    out = []
    for w in weights:
        n, k = w.shape
        if n % 128 or k % 128:
            raise ValueError(f"NVFP4 linear {tuple(w.shape)}: both sizes must be multiples of 128")
        if scale_search is None:
            packed, sf = nvfp4.quantize(w, g)
        else:
            col = input_sq if scale_search == "act" else None
            packed, sf = nvfp4.quantize_scale_search(w, g, weight=col)
        out.append({"weight": packed.cpu(), "weight_scale": sf.view(torch.float8_e4m3fn).cpu(),
                    "weight_scale_2": s_w.clone(), "input_scale": s_in.clone()})
    return out


def _source_tensors(model_dir: Path):
    """name -> (file, name) over a single or sharded safetensors checkpoint."""
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        wm = json.loads(index.read_text())["weight_map"]
        return {n: model_dir / f for n, f in wm.items()}
    with safe_open(model_dir / "model.safetensors", framework="pt") as f:
        return {n: model_dir / "model.safetensors" for n in f.keys()}


def export_nvfp4(src_dir: str | Path, dst_dir: str | Path, input_amax: dict[str, float],
                 calibration: dict, device: str = "cuda", scale_search: str | None = None,
                 input_sq: dict[str, torch.Tensor] | None = None) -> dict:
    """Write the NVFP4 checkpoint of src_dir into dst_dir (ModelOpt format, one safetensors file)."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    cfg = json.loads((src_dir / "config.json").read_text())
    if "quantization_config" in cfg:
        raise ValueError("the source checkpoint is already quantized: quantize from bf16 weights")
    where = _source_tensors(src_dir)
    handles: dict[Path, object] = {}

    def get(name: str) -> torch.Tensor:
        f = where[name]
        if f not in handles:
            handles[f] = safe_open(f, framework="pt")
        return handles[f].get_tensor(name)

    out: dict[str, torch.Tensor] = {}
    done = set()
    for i in range(cfg["num_hidden_layers"]):
        for blk, groups in GROUPS.items():
            for members in groups:
                names = [f"model.layers.{i}.{blk}.{m}" for m in members]
                amax = [input_amax[n] for n in names]
                # Members of a group read the same input: their amax must agree (a check that the
                # calibration hooks saw what the fusion assumes).
                if max(amax) != min(amax):
                    raise ValueError(f"{names}: different input amax {amax} for one fused input")
                sq = input_sq[names[0]].to(device) if scale_search == "act" else None
                qs = quantize_group([get(f"{n}.weight").to(device) for n in names], amax[0], scale_search, sq)
                for n, q in zip(names, qs):
                    for key, t in q.items():
                        out[f"{n}.{key}"] = t
                    done.add(f"{n}.weight")
        torch.cuda.empty_cache()
    for name in where:                       # embeddings, norms, an untied lm_head: unchanged
        if name not in done:
            out[name] = get(name)
    del handles
    dst_dir.mkdir(parents=True, exist_ok=True)
    save_file(out, dst_dir / "model.safetensors", metadata={"format": "pt"})
    quant = {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": nvfp4.BLOCK,
             "kv_cache_quant_algo": None, "exclude_modules": ["lm_head"]}
    cfg["quantization_config"] = quant
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (dst_dir / "hf_quant_config.json").write_text(json.dumps(
        {"producer": {"name": "qengine", "version": "phase-6"},
         "quantization": {k: v for k, v in quant.items() if k != "quant_method"}}, indent=2) + "\n")
    (dst_dir / "qengine_calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    for f in src_dir.iterdir():              # tokenizer, chat template, generation config, license
        if f.is_file() and not f.name.startswith("model") and f.name != "config.json" and f.suffix != ".safetensors":
            shutil.copy2(f, dst_dir / f.name)
    return {"tensors": len(out), "bytes": sum(t.numel() * t.element_size() for t in out.values())}
