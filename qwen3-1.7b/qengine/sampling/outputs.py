"""Per-token output types that cross the process boundary (phase 5).

Kept apart from qengine/sampling/logprobs.py, which imports torch and our Triton kernels: the API
process imports this module to decode engine messages and must not load torch, Triton or
FlashInfer (seconds of import time and ~hundreds of MB of RAM it would never use).
"""

from __future__ import annotations

from typing import NamedTuple


class TokenLogprob(NamedTuple):
    token_id: int
    logprob: float
    rank: int
    top: list[tuple[int, float]]  # (token_id, logprob), most likely first; N entries
