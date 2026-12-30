"""EAGLE-3 draft head (Li et al. 2025) for Qwen3-1.7B: a one-layer Llama decoder fed with the
target's own hidden states.

Inputs at draft position p (predicts the token at p + 2):

    e = embed(token at p + 1)                 the target's embedding table (shared)
    h = fc([a_low | a_mid | a_high])          target residual stream at the inputs of layers
                                              2, 14, 25 at position p (6144 -> 2048)
        or, for the draft's own later steps, the draft's previous pre-norm output

    x = [input_layernorm(e) | hidden_norm(h)]  (4096)
    a = o_proj(attn(q, k, v of x))             own 1-layer paged KV cache, RoPE theta 1e6, GQA 16/8
    r = h + a;  m = mlp(post_attention_layernorm(r));  pre = m + r
    logits = lm_head(norm(pre))                over a 32k draft vocabulary; target id = id + d2t[id]

The checkpoint (AngelSlim/Qwen3-1.7B_eagle3) has the same tensor names as vLLM's llama_eagle3.

The module has the interface the ModelRunner needs (cfg, engine, model.rotary_emb, forward with
batch=...), so the draft runs through the same paged runner and CUDA graphs as the target. The
hidden input does not fit that interface; it goes through a fixed buffer (hidden_in) that the
proposer fills before each forward, and the pre-norm output comes back in hidden_out.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from qengine.config import EngineConfig, Qwen3Config
from qengine.model.layers.rmsnorm import RMSNorm
from qengine.model.layers.rope import RotaryEmbedding, apply_rope
from qengine.cache.paged_kv_cache import to_kv_dtype


def default_aux_layers(num_layers: int) -> tuple[int, int, int]:
    """Where EAGLE-3 taps the target (inputs of these layers): vLLM / SpecForge default."""
    return (2, num_layers // 2, num_layers - 3)


class _Inner(nn.Module):
    """Holds what the runner reads under model.model: the RoPE table and the embedding."""

    def __init__(self, embed_tokens: nn.Module, head_dim: int, theta: float):
        super().__init__()
        self.embed_tokens = embed_tokens
        self.rotary_emb = RotaryEmbedding(head_dim, theta)


class Eagle3Draft(nn.Module):
    def __init__(self, cfg: Qwen3Config, draft_vocab: int, target_hidden: int, embed_tokens: nn.Module,
                 engine: EngineConfig, max_tokens: int):
        super().__init__()
        self.cfg = cfg
        # The draft has no batch-invariant GEMMs of its own; the runner only uses the flag for
        # its attention kernel choice. Proposals never change the output (the target verifies),
        # so the draft needs no invariance.
        self.engine = engine
        H, D = cfg.hidden_size, cfg.head_dim
        self.num_heads, self.num_kv_heads, self.head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, D
        self.model = _Inner(embed_tokens, D, cfg.rope_theta)
        self.fc = nn.Linear(3 * target_hidden, H, bias=False)
        self.input_layernorm = RMSNorm(H, cfg.rms_norm_eps)
        self.hidden_norm = RMSNorm(H, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(2 * H, cfg.q_size, bias=False)
        self.k_proj = nn.Linear(2 * H, cfg.kv_size, bias=False)
        self.v_proj = nn.Linear(2 * H, cfg.kv_size, bias=False)
        self.o_proj = nn.Linear(cfg.q_size, H, bias=False)
        self.post_attention_layernorm = RMSNorm(H, cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(H, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(H, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, H, bias=False)
        self.norm = RMSNorm(H, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(H, draft_vocab, bias=False)
        self.register_buffer("d2t", torch.zeros(draft_vocab, dtype=torch.long), persistent=False)
        self.hidden_in = None   # [max_tokens, H], allocated by to_device()
        self.hidden_out = None
        self._max_tokens = max_tokens

    def alloc_buffers(self) -> None:
        w = self.q_proj.weight
        self.hidden_in = torch.zeros(self._max_tokens, self.cfg.hidden_size, dtype=w.dtype, device=w.device)
        self.hidden_out = torch.zeros_like(self.hidden_in)

    def to_target_ids(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids + self.d2t[draft_ids]

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, batch=None,
                logits_indices: torch.Tensor | None = None) -> torch.Tensor:
        T = input_ids.shape[0]
        h = self.hidden_in[:T]
        e = self.model.embed_tokens(input_ids)
        x = torch.cat([self.input_layernorm(e), self.hidden_norm(h)], dim=-1)
        q = self.q_proj(x).view(T, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(T, self.num_kv_heads, self.head_dim)
        rot = self.model.rotary_emb
        cos = rot.cos_table.index_select(0, positions)
        sin = rot.sin_table.index_select(0, positions)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k_rows, v_rows = batch.cache.slots(0)
        # All rows' K/V are written before attention reads them: a later row of the same
        # request (same block table, later position) sees the earlier ones (causal).
        k_rows.index_copy_(0, batch.slot_mapping, to_kv_dtype(k, k_rows.dtype))
        v_rows.index_copy_(0, batch.slot_mapping, to_kv_dtype(v, v_rows.dtype))
        a = self.o_proj(batch.attend(0, q).view(T, -1))
        r = a + h
        m = self.down_proj(F.silu(self.gate_proj(y := self.post_attention_layernorm(r))) * self.up_proj(y))
        pre = m + r
        self.hidden_out[:T].copy_(pre)
        out = self.norm(pre)
        if logits_indices is not None:
            out = out.index_select(0, logits_indices)
        return self.lm_head(out)


def load_eagle3(path: str | Path, target, max_tokens: int) -> Eagle3Draft:
    """Build the head from its config.json + pytorch_model.bin, in the target's dtype/device.
    The .bin is read with weights_only=True (plain tensors, no pickled code)."""
    path = Path(path)
    c = json.loads((path / "config.json").read_text())
    if c.get("num_hidden_layers") != 1 or "draft_vocab_size" not in c:
        raise ValueError(f"{path} is not a one-layer EAGLE-3 head")
    tcfg = target.cfg
    cfg = replace(tcfg, hidden_size=c["hidden_size"], intermediate_size=c["intermediate_size"], num_hidden_layers=1,
                  num_attention_heads=c["num_attention_heads"], num_key_value_heads=c["num_key_value_heads"],
                  head_dim=c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
                  rms_norm_eps=c["rms_norm_eps"], rope_theta=c["rope_theta"],
                  max_position_embeddings=tcfg.max_position_embeddings, quant_method=None)
    if c["vocab_size"] != tcfg.vocab_size or c["hidden_size"] != tcfg.hidden_size:
        raise ValueError("the head was trained for another target (vocab or hidden size differ)")
    engine = target.engine
    sd = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model = Eagle3Draft(cfg, c["draft_vocab_size"], tcfg.hidden_size, target.model.embed_tokens, engine, max_tokens)
    names = {"fc.weight": "fc.weight", "norm.weight": "norm.weight", "lm_head.weight": "lm_head.weight"}
    for n in ("input_layernorm", "hidden_norm", "post_attention_layernorm"):
        names[f"midlayer.{n}.weight"] = f"{n}.weight"
    for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
        names[f"midlayer.self_attn.{n}.weight"] = f"{n}.weight"
    for n in ("gate_proj", "up_proj", "down_proj"):
        names[f"midlayer.mlp.{n}.weight"] = f"{n}.weight"
    own = dict(model.named_parameters())
    dtype = target.model.embed_tokens.weight.dtype
    dev = target.model.embed_tokens.weight.device
    loaded = set()
    for k, v in sd.items():
        if k in ("d2t", "t2d"):
            continue
        if k not in names:
            raise ValueError(f"unexpected tensor {k} in the EAGLE-3 checkpoint")
        p = own[names[k]]
        if tuple(p.shape) != tuple(v.shape):
            raise ValueError(f"{k}: shape {tuple(v.shape)}, expected {tuple(p.shape)}")
        p.data = v.to(device=dev, dtype=dtype)
        loaded.add(names[k])
    missing = {n for n in own if not n.startswith("model.embed_tokens")} - loaded
    if missing:
        raise ValueError(f"EAGLE-3 checkpoint misses {sorted(missing)}")
    model.d2t = sd["d2t"].to(dev)
    model.model.rotary_emb.to(dev)  # inv_freq: the RoPE table is built on its device
    model.alloc_buffers()
    return model
