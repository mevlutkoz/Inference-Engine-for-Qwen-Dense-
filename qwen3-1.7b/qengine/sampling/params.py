"""Per-request generation settings (phase 4).

Each request carries its own SamplingParams; one batch can mix greedy requests, creative ones
(temperature 1.0, top-p 0.95) and strict ones (temperature 0.6, top-k 20) in the same step.

Defaults are "greedy, no filters", so an engine call without parameters reproduces phases 1-3.
The API layer (phase 5) applies OpenAI's defaults (temperature 1.0) on top of this.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    ignore_eos: bool = False
    # 0.0 = greedy (argmax). > 0: logits are divided by it before softmax; < 1 sharpens the
    # distribution, > 1 flattens it.
    temperature: float = 0.0
    # Keep only the k most likely tokens. 0 (or >= vocab size) = no top-k filter.
    top_k: int = 0
    # Keep the smallest set of most likely tokens whose probability adds up to >= top_p.
    # 1.0 = no top-p filter.
    top_p: float = 1.0
    # Drop tokens whose probability is below min_p x (probability of the most likely token).
    # 0.0 = no min-p filter.
    min_p: float = 0.0
    # Per-request seed. None: draws come from the engine's shared generator (reproducible only
    # for the same batch). An int: the request's own random stream, keyed by (seed, output
    # index), so the same seed gives the same tokens in any batch and after preemption
    # (bit-identical in batch-invariant mode, where the logits are bit-identical too).
    seed: int | None = None
    keep_logits: bool = False  # tests: keep each sampled step's logits (fp32, CPU)

    def __post_init__(self):
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if not self.temperature >= 0.0:  # also rejects NaN
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0 (0 = disabled), got {self.top_k}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")
        if self.seed is not None and not (isinstance(self.seed, int) and 0 <= self.seed < 2**64):
            raise ValueError(f"seed must be an int in [0, 2^64), got {self.seed!r}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0
