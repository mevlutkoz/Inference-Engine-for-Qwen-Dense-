"""A request and its state (phase 3, sub-step 3).

One number tracks the progress of a request, as in vLLM V1:

    token_ids     = prompt + tokens generated so far       (what the request IS)
    num_computed  = how many of them already have K/V in the cache   (what is DONE)

    fresh prompt of 29 tokens:  num_computed 0        -> up to 29 new tokens (fewer if chunked)
    decoding:                   num_computed len - 1  -> 1 new token (the last sampled one)
    after preemption:           num_computed 0 again  -> prompt AND generated tokens recomputed

A step samples a new token only when it reaches the end: num_computed + new == len(token_ids).
So prefill, chunked prefill, decode and recompute after preemption are the same code path.
"""

from __future__ import annotations

import enum
import itertools

import torch

from qengine.cache.block_pool import hash_block
from qengine.cache.paged_kv_cache import SequenceBlocks
from qengine.sampling.params import SamplingParams  # noqa: F401  (re-exported: engine API)


class RequestStatus(enum.Enum):
    WAITING = "waiting"    # not admitted yet, or preempted (holds no blocks)
    RUNNING = "running"    # holds blocks, scheduled every step
    FINISHED = "finished"  # blocks returned


_ids = itertools.count()


class Request:
    def __init__(self, prompt_ids: list[int], params: SamplingParams, eos_token_ids, block_size: int,
                 request_id: str | None = None):
        if not prompt_ids:
            raise ValueError("empty prompt")
        self.request_id = request_id if request_id is not None else str(next(_ids))
        self.prompt_len = len(prompt_ids)
        self.token_ids = list(prompt_ids)
        self.params = params
        self.eos_token_ids = frozenset(eos_token_ids)
        self.num_computed = 0
        self.seq = SequenceBlocks(block_size)
        self.status = RequestStatus.WAITING
        self.finish_reason: str | None = None  # "eos" | "stop" | "length" | "max_model_len" | "abort"
        self.stop_reason: str | int | None = None  # the stop string or stop token id that matched
        self.detok = None  # IncrementalDetokenizer, when the engine has a tokenizer (phase 4)
        self.matcher = None  # xgrammar GrammarMatcher for structured output (phase 4)
        self.num_preemptions = 0
        # Prompt tokens found in the prefix cache at the first admission (usage reporting).
        self.num_cached_tokens: int | None = None
        self.step_logits: list[torch.Tensor] = []
        # One TokenLogprob per output token when params.logprobs is set (phase 4). Preemption
        # keeps generated tokens, so it keeps their logprobs too: only new tokens add entries.
        self.logprobs: list | None = [] if params.logprobs is not None else None
        # Prefix caching: chained hashes of the FULL blocks of token_ids (computed lazily, at
        # most one new hash per 16 tokens), and how many of seq.blocks are registered as cached.
        self.block_hashes: list[bytes] = []
        self.num_registered = 0

    def ensure_hashes(self, num_blocks: int) -> list[bytes]:
        """Hashes of the first num_blocks full blocks (num_blocks <= num_tokens // block_size)."""
        bs = self.seq.block_size
        while len(self.block_hashes) < num_blocks:
            i = len(self.block_hashes)
            parent = self.block_hashes[-1] if i else None
            self.block_hashes.append(hash_block(parent, self.token_ids[i * bs:(i + 1) * bs]))
        return self.block_hashes[:num_blocks]

    @property
    def output_ids(self) -> list[int]:
        return self.token_ids[self.prompt_len:]

    @property
    def text(self) -> str | None:
        """The output text (cut at a stop string), or None without a tokenizer."""
        return self.detok.text if self.detok is not None else None

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def num_pending(self) -> int:
        """Tokens without K/V yet: 1 while decoding, more while (re)prefilling."""
        return self.num_tokens - self.num_computed

    def __repr__(self) -> str:
        return (f"Request({self.request_id}, {self.status.value}, computed {self.num_computed}/{self.num_tokens}, "
                f"out {len(self.output_ids)})")
