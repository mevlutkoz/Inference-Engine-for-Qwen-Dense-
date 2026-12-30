"""CUDA graph for the decode step (phase 2, sub-step 6).

Why: an eager decode step is ~1000 kernel launches. Each launch costs the CPU a few
microseconds of Python + driver work; when the CPU cannot stay ahead, the GPU waits between
kernels. A CUDA graph records the whole step once and replays it with ONE launch: the GPU
gets the full list of kernels with all arguments, and no Python runs per kernel.

    eager:  CPU |launch|launch|launch|...(x1000)...|sync|
            GPU    |k1|  |k2|  |k3| ...
    graph:  CPU |replay|sync|
            GPU    |k1|k2|k3|...|        (back to back)

What a graph freezes: every kernel, its grid and EVERY argument, including tensor addresses
and Python scalars. So everything that changes between steps must live in GPU memory at a
fixed address and be changed in place:

    ids  [1]  the input token      written by the graph itself (argmax of this step)
    pos  [1]  the position          incremented by the graph itself (pos += 1)
    attention length / page table   FlashInfer's fixed buffers, refilled by plan() on the host

One step:  host: kv_cache.plan_decode(len)  ->  graph.replay()  ->  int(ids)  (EOS check)
generate() overlaps the next step's plan (~50 µs of CPU) with the running replay:

    CPU  |replay i|plan i+1|.......wait.......|replay i+1|plan i+2|....
    GPU           |=========== step i ========|=========== step i+1 ====

The other side of the same rule: every tensor the graph reads must keep its address for the
graph's lifetime: weights (the loader copies in place), the KV cache, the RoPE table
(precompute() keeps an existing table), FlashInfer's buffers. Replacing one of them silently
makes the graph read freed memory.
"""

from __future__ import annotations

import weakref

import torch

from qengine.cache.kv_cache import KVCache

_CAPTURE_STREAMS: dict[int, torch.cuda.Stream] = {}


def capture_stream(device=None) -> torch.cuda.Stream:
    """The one stream every CUDA-graph warm-up and capture of this process runs on (per device).

    Why one fixed stream: some FlashInfer GEMMs (the FP8 groupwise GEMM of phase 6) keep a
    40 MiB scratch workspace PER CUDA STREAM, in a process-wide dict that is never freed. A fresh
    torch.cuda.Stream() for every warm-up, plus the fresh capture stream torch.cuda.graph()
    makes by default, left 9 x 40 MiB behind per capture round (tests/test_graph_memory.py).
    vLLM and SGLang also capture all graphs on one dedicated stream. Sharing the workspace is
    safe because our graphs replay one after another on one stream, never concurrently."""
    index = torch.cuda.current_device() if device is None else torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    if index not in _CAPTURE_STREAMS:
        _CAPTURE_STREAMS[index] = torch.cuda.Stream(device=index)
    return _CAPTURE_STREAMS[index]


class DecodeGraph:
    def __init__(self, model, kv_cache: KVCache):
        dev = kv_cache.k.device
        self.model = model
        # The cache owns this graph (kv_cache.graphs); a strong reference back would make a
        # cycle that keeps model, cache and the graph's memory pool alive until Python's cycle
        # collector happens to run (it caused OOMs in the test suite). A weak proxy breaks it.
        self.kv_cache = weakref.proxy(kv_cache)
        self.scale = model.cfg.head_dim ** -0.5
        self.ids = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.logits: torch.Tensor | None = None  # [1, vocab], written by every replay

    def _step(self) -> torch.Tensor:
        logits = self.model(self.ids, last_only=True, kv_cache=self.kv_cache, decode_positions=self.pos)
        # The next input is produced on the GPU, directly into the input buffer.
        self.ids.copy_(torch.argmax(logits[0]).view(1))
        self.pos.add_(1)
        return logits

    def capture(self, seq_len: int) -> None:
        """Record one decode step. ids/pos must ALREADY hold the real next input: warm-up runs
        the step for real, and with stale buffers it would write K/V of a wrong token at a
        wrong position (it did: position 0 got overwritten, sub-step 6). With the real inputs
        the warm-up computes exactly the step that is replayed next, so its K/V write is
        harmless; the buffers are restored so the replay starts from the same inputs."""
        self.kv_cache.plan_decode(seq_len, self.scale)
        saved = (self.ids.clone(), self.pos.clone())
        # Warm up on a side stream (PyTorch's rule for capture): first-call work such as
        # cuBLAS handle creation or Triton autotuning must not happen inside the capture.
        side = capture_stream(self.ids.device)  # the same stream as the capture below
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._step()
                self.ids.copy_(saved[0])
                self.pos.copy_(saved[1])
        torch.cuda.current_stream().wait_stream(side)
        rope = self.model.model.rotary_emb
        self._table_ptrs = (rope.cos_table.data_ptr(), rope.sin_table.data_ptr())
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            # Tensors allocated in here come from the graph's private memory pool and keep
            # their addresses for every replay: no allocator calls when replaying.
            self.logits = self._step()
        # Capture does not execute kernels, but restore anyway: the inputs must be exactly
        # what the first replay expects.
        self.ids.copy_(saved[0])
        self.pos.copy_(saved[1])

    def plan(self, seq_len: int) -> None:
        """Host-side preparation of a step over positions 0 .. seq_len-1 (FlashInfer metadata
        into the fixed buffers). May run while the GPU still executes the previous replay:
        its copies are queued on the same stream AFTER that replay, so the running step still
        reads the old values."""
        self.kv_cache.plan_decode(seq_len, self.scale)

    def replay(self) -> None:
        rope = self.model.model.rotary_emb
        # Cheap guard for the address rule above (two integer compares on the host).
        if (rope.cos_table.data_ptr(), rope.sin_table.data_ptr()) != self._table_ptrs:
            raise RuntimeError("RoPE table was reallocated after the decode graph was captured")
        self.graph.replay()

    def step(self, seq_len: int) -> None:
        """Plan + replay, no overlap (tests, profiling)."""
        self.plan(seq_len)
        self.replay()


def decode_graph(model, kv_cache: KVCache, first_ids: torch.Tensor, pos: int) -> DecodeGraph:
    """The decode graph for this (model, cache) pair, with its inputs set to the first decode
    step (token first_ids [1] at position pos); captured on first use. The graph holds the
    cache's and the model's tensor addresses, so it is only valid for exactly these two."""
    g = kv_cache.graphs.get(id(model))
    if g is None or g.model is not model:
        g = DecodeGraph(model, kv_cache)
        kv_cache.graphs[id(model)] = g
    g.ids.copy_(first_ids)  # prefill's argmax, already on the GPU
    g.pos.fill_(pos)        # a fill kernel with a scalar argument, no host->device copy
    if g.graph is None:
        g.capture(pos + 1)
    return g
