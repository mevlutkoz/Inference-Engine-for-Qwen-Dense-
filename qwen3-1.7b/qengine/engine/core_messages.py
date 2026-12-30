"""Messages between the API process and the engine core process (phase 5, sub-step 1).

Two one-way ZeroMQ channels, as in vLLM V1:

    API process  --PUSH--> [AddRequest | AbortRequests | Shutdown]       --PULL-->  engine core
    API process  <--PULL-- [Ready | EngineCoreOutputs | EngineDead]       <--PUSH--  engine core

Every message is a msgspec Struct, encoded as msgpack. Why msgspec instead of pickle:
- typed decoding: the receiver names the types it accepts, and a malformed message is an
  error instead of arbitrary objects (pickle can run code while loading);
- speed: `array_like=True` encodes a struct as a msgpack array (no field names on the wire), and
  decoding straight into structs skips building intermediate dicts.

`tag=True` adds the class name as the first array element, so one decoder can tell an
AddRequest from an AbortRequests (a tagged union).

The engine core sends ONE EngineCoreOutputs per step with an entry for every request that got a
token in that step (vLLM batches the same way): at 64 running requests that is 1 message per
~12 ms instead of 64.
"""

from __future__ import annotations

from dataclasses import dataclass

import msgspec

from qengine.sampling.outputs import TokenLogprob
from qengine.sampling.params import SamplingParams


@dataclass(frozen=True)
class EngineArgs:
    """Everything the engine core process needs to build the engine. Passed to the spawned
    process at start (pickled by multiprocessing), so plain values only."""

    model: str
    dtype: str = "bfloat16"
    num_blocks: int | None = None  # None: sized by the profile run (gpu_memory_utilization)
    max_batched_tokens: int = 2048
    max_num_seqs: int = 64
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.90
    enable_prefix_caching: bool = True
    cuda_graph: bool = True
    batch_invariant: bool = False
    kv_cache_dtype: str = "auto"  # phase 6: "auto" = the model dtype, "fp8" = E4M3 (vLLM's names)
    seed: int = 0  # the shared generator for unseeded sampled requests


# ---------------------------------------------------------------- API process -> engine core

class AddRequest(msgspec.Struct, tag=True, array_like=True):
    request_id: str
    prompt_ids: list[int]
    # A dataclass field: msgspec encodes it as a map and, on decode, rebuilds it through
    # __init__, so SamplingParams.__post_init__ validates it again on the engine side.
    params: SamplingParams


class AbortRequests(msgspec.Struct, tag=True, array_like=True):
    request_ids: list[str]


class Shutdown(msgspec.Struct, tag=True, array_like=True):
    pass


CoreInput = AddRequest | AbortRequests | Shutdown


# ---------------------------------------------------------------- engine core -> API process

class Ready(msgspec.Struct, tag=True, array_like=True):
    """Handshake after the model is loaded and the CUDA graphs are captured."""
    model: str
    max_model_len: int
    num_blocks: int
    block_size: int
    max_num_seqs: int
    vocab_size: int
    eos_token_ids: list[int]
    memory: dict[str, int]  # the profile run's numbers (bytes / blocks), for /metrics and logs


class SchedulerStats(msgspec.Struct, array_like=True):
    num_running: int
    num_waiting: int
    num_free_blocks: int   # free KV blocks (includes free blocks that still hold cached prefixes)
    num_blocks: int
    num_preemptions: int   # since start
    prefix_query_tokens: int
    prefix_hit_tokens: int
    num_steps: int
    step_tokens: int       # tokens processed by the step this message reports (0 if none ran)


class EngineCoreOutput(msgspec.Struct, array_like=True, omit_defaults=True):
    request_id: str
    new_token_ids: list[int]
    # None while running. Otherwise eos | stop | length | max_model_len | error
    # ("abort" is never sent: the API process started the abort and already knows).
    finish_reason: str | None = None
    stop_reason: int | None = None          # the stop_token_id that matched, if any
    logprobs: TokenLogprob | None = None    # for the new token, if the request asked for them
    num_cached_tokens: int | None = None    # set on the finishing output (usage reporting)
    error: str | None = None                # set with finish_reason "error" (add_request failed)


class EngineCoreOutputs(msgspec.Struct, tag=True, array_like=True):
    outputs: list[EngineCoreOutput]
    stats: SchedulerStats
    timestamp: float  # time.monotonic() of the engine core when the step ended


class EngineDead(msgspec.Struct, tag=True, array_like=True):
    """The engine core hit an unrecoverable error; it exits after sending this."""
    error: str


CoreOutput = Ready | EngineCoreOutputs | EngineDead
