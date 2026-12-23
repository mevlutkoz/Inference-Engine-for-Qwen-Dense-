"""Per-request generation settings (phase 4).

Each request carries its own SamplingParams; one batch can mix greedy requests, creative ones
(temperature 1.0, top-p 0.95) and strict ones (temperature 0.6, top-k 20) in the same step.

Defaults are "greedy, no filters", so an engine call without parameters reproduces phases 1-3.
The API layer (phase 5) applies OpenAI's defaults (temperature 1.0) on top of this.
"""

from __future__ import annotations

from dataclasses import dataclass, field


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
    # Penalties (vLLM semantics, applied to the logits before temperature, greedy rows too):
    # repetition (HF/CTRL formula): every token seen in the prompt or the output so far has its
    # logit divided by the penalty if positive, multiplied if negative. 1.0 = off; > 1 discourages.
    repetition_penalty: float = 1.0
    # OpenAI formulas, output tokens only: logit -= frequency_penalty * (times the token was
    # generated), logit -= presence_penalty * (1 if it was generated at all). 0.0 = off.
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    # Stop tokens (EOS) are forbidden until this many tokens have been generated.
    min_tokens: int = 0
    # Stop strings: generation ends when the output TEXT contains one of them (finish_reason
    # "stop"). The text is cut before it unless include_stop_str_in_output. Needs an engine with
    # a tokenizer. A single string is accepted too.
    stop: list[str] = field(default_factory=list)
    include_stop_str_in_output: bool = False
    # Extra token ids that end generation like EOS (finish_reason "stop"); also checked when
    # ignore_eos is set, and masked by min_tokens like EOS.
    stop_token_ids: list[int] = field(default_factory=list)
    # Leave special tokens such as <|im_end|> out of the text (vLLM's default).
    skip_special_tokens: bool = True
    # Structured output (XGrammar), at most one: a JSON schema (dict or JSON text), a regex, or
    # an EBNF grammar (GBNF syntax). Every sampled token keeps the output a valid prefix, and
    # the request ends when the grammar is complete (only EOS is legal then). Needs an engine
    # with a tokenizer.
    json_schema: dict | str | None = None
    regex: str | None = None
    grammar: str | None = None
    # An XGrammar structural tag (dict or JSON text): a sequence of free and constrained parts,
    # e.g. free reasoning up to "</think>", then a JSON schema (phase 5, qengine/server/reasoning.py).
    structural_tag: dict | str | None = None
    # Return log-probabilities: None = off; N = the sampled token's raw logprob and rank plus the
    # N most likely tokens (0 <= N <= 20). See qengine/sampling/logprobs.py.
    logprobs: int | None = None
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
        if not self.repetition_penalty > 0.0:
            raise ValueError(f"repetition_penalty must be > 0, got {self.repetition_penalty}")
        for name in ("frequency_penalty", "presence_penalty"):
            if not -2.0 <= getattr(self, name) <= 2.0:  # OpenAI's range
                raise ValueError(f"{name} must be in [-2, 2], got {getattr(self, name)}")
        if not 0 <= self.min_tokens <= self.max_new_tokens:
            raise ValueError(f"min_tokens must be in [0, max_new_tokens], got {self.min_tokens}")
        if isinstance(self.stop, str):
            self.stop = [self.stop]
        self.stop = list(self.stop)
        if not all(isinstance(s, str) and s for s in self.stop):
            raise ValueError(f"stop must be non-empty strings, got {self.stop!r}")
        self.stop_token_ids = list(self.stop_token_ids)
        if not all(type(t) is int and t >= 0 for t in self.stop_token_ids):
            raise ValueError(f"stop_token_ids must be non-negative ints, got {self.stop_token_ids!r}")
        if sum(x is not None for x in (self.json_schema, self.regex, self.grammar, self.structural_tag)) > 1:
            raise ValueError("set at most one of json_schema, regex, grammar, structural_tag")
        if self.structured and self.min_tokens:
            # Once the grammar is complete only EOS is legal; min_tokens would forbid it too.
            raise ValueError("min_tokens cannot be combined with structured output")
        if self.logprobs is not None and not (type(self.logprobs) is int and 0 <= self.logprobs <= 20):
            raise ValueError(f"logprobs must be None or an int in [0, 20], got {self.logprobs!r}")
        if self.seed is not None and not (isinstance(self.seed, int) and 0 <= self.seed < 2**64):
            raise ValueError(f"seed must be an int in [0, 2^64), got {self.seed!r}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0

    @property
    def structured(self) -> bool:
        return (self.json_schema is not None or self.regex is not None or self.grammar is not None
                or self.structural_tag is not None)

    @property
    def has_penalties(self) -> bool:
        return self.repetition_penalty != 1.0 or self.frequency_penalty != 0.0 or self.presence_penalty != 0.0
