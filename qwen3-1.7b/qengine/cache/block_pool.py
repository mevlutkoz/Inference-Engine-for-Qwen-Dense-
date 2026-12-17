"""Block pool: host-side bookkeeping of the paged KV cache's blocks (phase 3, sub-step 1).

The GPU memory is one big array of blocks (paged_kv_cache.py); this file only decides WHICH
block is used by whom. Same design as vLLM V1's block pool:

    blocks:      [0 = null] [1] [2] [3] ... [N-1]     every KVBlock object created once, up front
    free queue:  head -> 7 <-> 3 <-> 12 <-> ... <- tail

    allocate(n): take n blocks from the HEAD of the free queue, ref_cnt = 1
    free(blocks): ref_cnt -= 1; a block whose count reaches 0 is appended to the TAIL

So the head always holds the block that has been free the longest. With prefix caching
(sub-step 4) a freed block keeps its contents and its hash until it is handed out again; taking
from the head therefore evicts the least recently used cached block first (LRU). That is also
why the queue is a doubly linked list: a cache hit must take a block out of the MIDDLE of the
queue in O(1).

ref_cnt counts the requests that use a block. Without prefix caching it is 0 or 1; with prefix
caching several requests can share a block (a common system prompt), and it only returns to
the free queue when the last of them is done.

Block 0 is never handed out: the "null block". Padded slots of a CUDA-graph batch (sub-step 5)
write their dummy K/V there, so they never corrupt a real request's cache.
"""

from __future__ import annotations

import hashlib
from array import array
from collections.abc import Sequence


def hash_block(parent: bytes | None, tokens: Sequence[int]) -> bytes:
    """Chained block hash (prefix caching, sub-step 4): sha256(parent hash || token ids).

    A block's K/V depends on its own tokens AND on every token before it (attention), so its
    identity must cover the whole prefix. Folding in the previous block's hash does that in O(1)
    per block:  h0 = H(-, t0..15),  h1 = H(h0, t16..31),  h2 = H(h1, t32..47) ...
    sha256 rather than Python's hash(): 256 bits make a collision (two different prefixes
    sharing K/V, a silent wrong answer) practically impossible; costs ~1 us per block.
    """
    h = hashlib.sha256(parent or b"")
    h.update(array("q", tokens).tobytes())  # int64 per token: unambiguous byte form
    return h.digest()


class KVBlock:
    __slots__ = ("block_id", "ref_cnt", "block_hash", "prev", "next")

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_cnt = 0
        self.block_hash: bytes | None = None  # contents' chained hash while cached (sub-step 4)
        self.prev: KVBlock | None = None  # free-queue links; None while the block is in use
        self.next: KVBlock | None = None

    def __repr__(self) -> str:
        return f"KVBlock({self.block_id}, ref={self.ref_cnt})"


class FreeBlockQueue:
    """Doubly linked list of free blocks with two sentinel nodes (no special cases at the ends)."""

    def __init__(self, blocks: list[KVBlock]):
        self._head = KVBlock(-1)  # sentinels, not real blocks
        self._tail = KVBlock(-1)
        self._head.next, self._tail.prev = self._tail, self._head
        self._len = 0
        for b in blocks:
            self.append(b)

    def __len__(self) -> int:
        return self._len

    def append(self, b: KVBlock) -> None:
        last = self._tail.prev
        last.next, b.prev, b.next, self._tail.prev = b, last, self._tail, b
        self._len += 1

    def remove(self, b: KVBlock) -> None:
        b.prev.next, b.next.prev = b.next, b.prev
        b.prev = b.next = None
        self._len -= 1

    def popleft(self) -> KVBlock:
        if self._len == 0:
            raise IndexError("no free blocks")
        b = self._head.next
        self.remove(b)
        return b

    def ids(self) -> list[int]:
        """Block ids from head to tail (tests and debugging)."""
        out, b = [], self._head.next
        while b is not self._tail:
            out.append(b.block_id)
            b = b.next
        return out


class BlockPool:
    def __init__(self, num_blocks: int):
        if num_blocks < 2:
            raise ValueError("need at least the null block and one real block")
        self.blocks = [KVBlock(i) for i in range(num_blocks)]
        self.null_block = self.blocks[0]
        self.null_block.ref_cnt = 1  # permanently "in use": never enters the free queue
        self.free_queue = FreeBlockQueue(self.blocks[1:])
        # Prefix cache: hash of a full block's (whole-prefix) contents -> the block holding it.
        # A block stays in this map while it is free, until allocate() hands it out again.
        self.cached: dict[bytes, KVBlock] = {}
        self.num_evictions = 0

    @property
    def num_blocks(self) -> int:
        """Usable blocks (the null block excluded)."""
        return len(self.blocks) - 1

    @property
    def num_free(self) -> int:
        return len(self.free_queue)

    def allocate(self, n: int) -> list[KVBlock]:
        # Check first, so a failed request takes nothing (no half-done allocation to undo).
        if n > self.num_free:
            raise RuntimeError(f"out of KV blocks: need {n}, free {self.num_free}")
        out = []
        for _ in range(n):
            b = self.free_queue.popleft()  # head = free for the longest time (LRU)
            self._evict(b)
            b.ref_cnt = 1
            out.append(b)
        return out

    def _evict(self, b: KVBlock) -> None:
        """b is about to be overwritten: its cached contents stop being findable."""
        if b.block_hash is not None:
            if self.cached.get(b.block_hash) is b:
                del self.cached[b.block_hash]
            b.block_hash = None
            self.num_evictions += 1

    # ---------------- prefix caching (sub-step 4) ----------------

    def lookup(self, hashes: Sequence[bytes]) -> list[KVBlock]:
        """Longest run of leading blocks whose contents are cached (in use or free)."""
        hits = []
        for h in hashes:
            b = self.cached.get(h)
            if b is None:
                break
            hits.append(b)
        return hits

    def touch(self, blocks: Sequence[KVBlock]) -> None:
        """Take a reference to cache hits. A hit that was free leaves the free queue (from the
        middle: that is why the queue is doubly linked) and can no longer be evicted."""
        for b in blocks:
            if b.ref_cnt == 0:
                self.free_queue.remove(b)
            b.ref_cnt += 1

    def cache_block(self, b: KVBlock, h: bytes) -> None:
        """Register a block that was just filled completely. If the same contents are already
        cached in another block (two requests computed the same prefix in the same step), the
        first one stays the cached copy; b remains an ordinary block."""
        if b.block_hash is None and h not in self.cached:
            b.block_hash = h
            self.cached[h] = b

    def free(self, blocks: list[KVBlock]) -> None:
        """Release one reference to each block, given in the sequence's order. Blocks are
        returned to the queue LAST block first: the end of a sequence is the least likely to
        be shared, so with prefix caching it should be evicted before the prefix blocks."""
        for b in reversed(blocks):
            if b is self.null_block:
                raise ValueError("the null block cannot be freed")
            if b.ref_cnt <= 0:
                raise RuntimeError(f"double free of block {b.block_id}")
            b.ref_cnt -= 1
            if b.ref_cnt == 0:
                self.free_queue.append(b)
