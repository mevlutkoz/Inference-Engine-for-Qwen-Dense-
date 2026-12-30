"""The linear-layer GEMM shapes of a Qwen3 model, read from its config (never hardcoded)."""

from qengine.config import Qwen3Config


def linear_shapes(cfg: Qwen3Config) -> dict[str, tuple[int, int]]:
    """{name: (N, K)} for the fused projections our engine runs (y = x @ W^T, W is N x K).

    Fused like the bf16 engine (phase 2, sub-step 3): one qkv_proj and one gate_up_proj.
    """
    h = cfg.hidden_size
    return {
        "qkv_proj": (cfg.q_size + 2 * cfg.kv_size, h),
        "o_proj": (h, cfg.q_size),
        "gate_up_proj": (2 * cfg.intermediate_size, h),
        "down_proj": (h, cfg.intermediate_size),
    }
