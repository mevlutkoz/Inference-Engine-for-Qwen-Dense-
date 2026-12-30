"""Model configuration read from a checkpoint's config.json.

Every architecture value the engine uses comes from here. Nothing is derived by a formula the
checkpoint did not state (for example head_dim is NOT hidden_size // num_attention_heads: for
Qwen3-0.6B that formula gives 64, but the real value is 128).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class UnsupportedConfigError(ValueError):
    """The checkpoint uses a feature this engine does not implement (yet)."""


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    torch_dtype: str
    # Weight format of the checkpoint (phase 6): None = plain bf16; "fp8" = Qwen's official FP8
    # block-wise format (E4M3 weights + one scale per 128x128 block, dynamic 1x128 activations).
    quant_method: str | None = None

    @property
    def q_size(self) -> int:
        """Width of the q projection output: all query heads side by side."""
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        """Width of the k (or v) projection output."""
        return self.num_key_value_heads * self.head_dim

    @property
    def num_kv_groups(self) -> int:
        """How many query heads share one KV head (GQA group size)."""
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_dict(cls, raw: dict) -> "Qwen3Config":
        _check_supported(raw)
        # Required keys are read with raw[...] so a missing key raises KeyError instead of
        # silently falling back to a default that might belong to a different model size.
        cfg = cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=int(raw["head_dim"]),
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(raw["rope_theta"]),
            max_position_embeddings=int(raw["max_position_embeddings"]),
            tie_word_embeddings=bool(raw["tie_word_embeddings"]),
            torch_dtype=str(raw.get("torch_dtype", raw.get("dtype", "bfloat16"))),
            quant_method=_quant_method(raw.get("quantization_config")),
        )
        if cfg.num_attention_heads % cfg.num_key_value_heads != 0:
            raise UnsupportedConfigError(
                f"num_attention_heads={cfg.num_attention_heads} is not a multiple of "
                f"num_key_value_heads={cfg.num_key_value_heads}"
            )
        return cfg

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "Qwen3Config":
        with open(Path(model_dir) / "config.json") as f:
            return cls.from_dict(json.load(f))


def _check_supported(raw: dict) -> None:
    """Refuse configs whose features our code would silently ignore.

    A silent mismatch is the worst kind of bug: the model runs, produces fluent-looking text,
    and is subtly wrong. So every feature we do not implement is an explicit error.
    """
    if raw.get("model_type") != "qwen3":
        raise UnsupportedConfigError(f"model_type must be 'qwen3', got {raw.get('model_type')!r}")
    if raw.get("attention_bias", False):
        # Qwen2 had q/k/v biases; Qwen3 has none. Our projections are bias-free.
        raise UnsupportedConfigError("attention_bias=true is not supported (Qwen3 has no bias)")
    if raw.get("hidden_act", "silu") != "silu":
        raise UnsupportedConfigError(f"hidden_act must be 'silu', got {raw.get('hidden_act')!r}")
    if raw.get("rope_scaling") is not None:
        # YaRN / linear scaling change the RoPE frequencies; plain RoPE would be wrong.
        raise UnsupportedConfigError(f"rope_scaling is not supported: {raw['rope_scaling']!r}")
    if raw.get("use_sliding_window", False):
        raise UnsupportedConfigError("sliding-window attention is not supported")
    if "head_dim" not in raw:
        raise UnsupportedConfigError("config.json must state head_dim explicitly")


def _quant_method(qc: dict | None) -> str | None:
    """Accept exactly the quantization format we implement; refuse every variation.

    Qwen's FP8 checkpoints say: quant_method fp8, fmt e4m3, activation_scheme dynamic,
    weight_block_size [128, 128]. A "static" activation scheme, another block size or an E5M2
    format would load without error into the wrong math, so each one is an explicit error.
    """
    if qc is None:
        return None
    method = qc.get("quant_method")
    if method == "modelopt":
        return _modelopt_method(qc)
    if method != "fp8":
        raise UnsupportedConfigError(f"quantization_config.quant_method {method!r} is not supported "
                                     "(only 'fp8' and 'modelopt' NVFP4)")
    want = {"fmt": "e4m3", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    for key, value in want.items():
        if qc.get(key) != value:
            raise UnsupportedConfigError(f"FP8 quantization_config.{key}={qc.get(key)!r} is not supported "
                                         f"(only {value!r})")
    # modules_to_not_convert lists modules kept in bf16. We keep the LM head, the embedding and
    # every norm in bf16 anyway; a *linear layer* inside the decoder left unquantized is a
    # format we do not implement.
    for name in qc.get("modules_to_not_convert") or []:
        if not (name == "lm_head" or name.endswith("layernorm") or name.endswith("norm")):
            raise UnsupportedConfigError(f"FP8 checkpoint keeps {name!r} unquantized: not supported")
    return "fp8"


def _modelopt_method(qc: dict) -> str:
    """NVIDIA ModelOpt's NVFP4 format (our own quantizer writes it too, quant/nvfp4_export.py):
    E2M1 weights, an E4M3 scale per 16 values along K, fp32 weight and STATIC input global
    scales. Every other ModelOpt variant (FP8, W4A8 AWQ, another group size, an FP8 KV cache
    with k_scale/v_scale tensors) would be wrong math or unknown tensors, so it is an error."""
    algo = qc.get("quant_algo")
    if algo != "NVFP4":
        raise UnsupportedConfigError(f"ModelOpt quant_algo {algo!r} is not supported (only 'NVFP4')")
    if qc.get("group_size") != 16:
        raise UnsupportedConfigError(f"NVFP4 group_size={qc.get('group_size')!r} is not supported (only 16)")
    if qc.get("kv_cache_quant_algo") is not None:
        # The engine's FP8 KV cache uses scale 1.0 (--kv-cache-dtype fp8); calibrated per-layer
        # KV scales from a checkpoint are not implemented.
        raise UnsupportedConfigError(f"NVFP4 kv_cache_quant_algo={qc.get('kv_cache_quant_algo')!r} "
                                     "is not supported (only none)")
    for name in qc.get("exclude_modules") or []:
        if name != "lm_head":
            raise UnsupportedConfigError(f"NVFP4 checkpoint keeps {name!r} unquantized: not supported")
    return "nvfp4"


@dataclass(frozen=True)
class EngineConfig:
    """Engine-side switches (phase 2+). Each optimization can be turned off on its own, so its
    effect can be measured and a bug can be bisected. `None` instead of an EngineConfig means
    the phase 1 reference model, which mirrors HF op by op."""

    fuse_weights: bool = True  # one qkv_proj and one gate_up_proj GEMM instead of 3 and 2
    # "flashinfer" (bf16/fp16 kernels) or "torch" (our matmul attention; also runs in fp32).
    attention_backend: str = "flashinfer"
    # residual add + RMSNorm: "triton" (our fused kernel, qengine/kernels/add_rmsnorm.py),
    # "flashinfer" (its fused_add_rmsnorm; multiplies the weight before rounding, unlike HF) or
    # "torch" (eager ops, ~9 kernels per norm). act_backend takes the same three values.
    norm_backend: str = "triton"
    # QK-Norm + RoPE: "triton" (one in-place kernel on the qkv GEMM output) or "torch".
    # SiLU x mul: "triton" (one kernel on the gate_up output) or "torch".
    # Both Triton kernels read the FUSED projection outputs; with fuse_weights=False the model
    # falls back to torch for them.
    qk_norm_rope_backend: str = "triton"
    act_backend: str = "triton"
    # Decode steps replay one captured CUDA graph (qengine/engine/cuda_graph.py); attention
    # then runs FlashInfer's paged decode wrapper over the same cache. False = eager decode
    # with single_decode_with_kv_cache (the sub-step 5 engine).
    cuda_graph: bool = True
    # Phase 3, sub-step 6: batch-invariant mode (opt-in). Every GEMM runs our Triton kernel with
    # a fixed K reduction order (qengine/kernels/bi_matmul.py) and the ModelRunner's attention
    # runs our Triton paged kernel with a fixed key order (qengine/kernels/bi_attention.py), so
    # a request's logits are bit-identical whatever else is in the batch, however its prompt is
    # chunked, and whether a token is computed in a prefill or a decode step. Applies to the
    # paged ModelRunner / LLMEngine path (the phase 2 single-request path keeps FlashInfer).
    batch_invariant: bool = False

    def __post_init__(self):
        if self.attention_backend not in ("flashinfer", "torch"):
            raise ValueError(f"unknown attention_backend {self.attention_backend!r}")
        allowed = {"norm_backend": ("triton", "torch", "flashinfer"),
                   "qk_norm_rope_backend": ("triton", "torch"),
                   "act_backend": ("triton", "torch", "flashinfer")}
        if self.cuda_graph and self.attention_backend != "flashinfer":
            raise ValueError("cuda_graph needs attention_backend='flashinfer' (graph-capable decode)")
        for name, ok in allowed.items():
            if getattr(self, name) not in ok:
                raise ValueError(f"unknown {name} {getattr(self, name)!r}")
