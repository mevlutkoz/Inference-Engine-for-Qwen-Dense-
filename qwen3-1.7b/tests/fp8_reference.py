"""An independent FP8 reference model for the phase-6 correctness tests.

HF transformers' own FP8 path needs the `accelerate` package (not a dependency of this
project). So the reference is built from parts that share nothing with our engine:

  * the model code is HF transformers' Qwen3 (eager attention), in bf16;
  * every decoder nn.Linear is replaced by RefFp8Linear: the official FP8 weights and scales,
    applied with the plain-PyTorch reference math of qengine/quant/fp8.py (dynamic 1x128
    activation quantization, fp32 matmul on dequantized operands, output rounded to bf16).
    That math reproduces Qwen's own checkpoint bit for bit (test_quant_reference.py);
  * weights come straight from the safetensors file, by HF's parameter names.

Not shared with the engine: our model code, our loader, the weight fusion (q/k/v, gate/up),
the Triton kernels, FlashInfer.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from qengine.quant import fp8


class RefFp8Linear(nn.Module):
    def __init__(self, wq: torch.Tensor, ws: torch.Tensor, matmul_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.register_buffer("wq", wq)
        self.register_buffer("ws", ws.float())
        # float32: an ordinary correct implementation. float64: (almost) exact summation. The
        # two differ only in how the K products are summed: their distance is the noise floor
        # of two correct FP8 implementations (see test_fp8_model.py).
        self.matmul_dtype = matmul_dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead, k = x.shape[:-1], x.shape[-1]
        a = fp8.dequantize_act(*fp8.quantize_act(x.reshape(-1, k))).to(self.matmul_dtype)
        y = a @ fp8.dequantize_weight(self.wq, self.ws).to(self.matmul_dtype).T   # dequantized per call
        return y.to(x.dtype).view(*lead, self.wq.shape[0])


@torch.no_grad()
def run_reference_fp8(fp8_dir: str | Path, ids_list: list[torch.Tensor],
                      matmul_dtype: torch.dtype = torch.float32) -> list[torch.Tensor]:
    """Logits [T, vocab] (fp32, CPU) of the reference FP8 model for each id sequence."""
    from transformers import AutoModelForCausalLM
    from transformers import Qwen3Config as HFQwen3Config

    fp8_dir = Path(fp8_dir)
    raw = json.loads((fp8_dir / "config.json").read_text())
    raw.pop("quantization_config")              # we replace the linears ourselves
    cfg = HFQwen3Config(**raw)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="eager")
    used = set()
    with safe_open(fp8_dir / "model.safetensors", framework="pt") as f:
        for parent_name, parent in list(model.named_modules()):
            for child_name, child in list(parent.named_children()):
                if type(child) is nn.Linear and ".layers." in f"{parent_name}.":
                    full = f"{parent_name}.{child_name}"
                    setattr(parent, child_name, RefFp8Linear(f.get_tensor(f"{full}.weight").cuda(),
                                                             f.get_tensor(f"{full}.weight_scale_inv").cuda(),
                                                             matmul_dtype))
                    used |= {f"{full}.weight", f"{full}.weight_scale_inv"}
        for name, p in model.named_parameters():   # tied lm_head is listed once, as the embedding
            p.data = f.get_tensor(name).to(torch.bfloat16)
            used.add(name)
        keys = set(f.keys())
    if cfg.tie_word_embeddings:
        used.add("lm_head.weight")                 # stored as a copy; HF ties it to the embedding
    assert used == keys, f"reference left tensors unused: {sorted(keys - used)[:5]}, missing {sorted(used - keys)[:5]}"
    model = model.cuda().eval()
    assert model.config._attn_implementation == "eager"
    out = [model(ids[None].cuda(), use_cache=False).logits[0].float().cpu() for ids in ids_list]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def mean_kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """Mean over positions of KL(P || Q), P and Q the softmax of the two logit rows (nats)."""
    lp = torch.log_softmax(p_logits.double(), dim=-1)
    lq = torch.log_softmax(q_logits.double(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(-1).mean().item()
