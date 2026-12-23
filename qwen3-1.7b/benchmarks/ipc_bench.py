"""Cost of the engine core <-> API process messages (phase 5, sub-step 1).

1. Serialization: encode + decode of one step's EngineCoreOutputs with R outputs (R = running
   requests), msgspec msgpack vs pickle, with and without 5 logprobs per token.
2. Round trip: a ping-pong of that message between two processes over ZMQ ipc:// sockets
   (PUSH/PULL each way, like the engine), i.e. two one-way trips + encode + decode on both sides.

CPU only (no GPU). Reported against the decode step it rides on: ~10 ms at bs=1 and ~12 ms at
bs=64 for Qwen3-1.7B (docs/BENCHMARKS.md, phase 4).

    uv run python benchmarks/ipc_bench.py
"""

from __future__ import annotations

import json
import multiprocessing
import pickle
import statistics
import sys
import tempfile
import time
from pathlib import Path

import msgspec
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qengine.engine.core_messages import CoreOutput, EngineCoreOutput, EngineCoreOutputs, SchedulerStats  # noqa: E402
from qengine.sampling.outputs import TokenLogprob  # noqa: E402


def make_msg(R: int, logprobs: int | None) -> EngineCoreOutputs:
    outs = []
    for i in range(R):
        lp = None
        if logprobs is not None:
            lp = TokenLogprob(1000 + i, -0.123456789, 3, [(2000 + j, -0.5 - j) for j in range(logprobs)])
        outs.append(EngineCoreOutput(f"chatcmpl-{i:032x}", [1000 + i], logprobs=lp))
    return EngineCoreOutputs(outs, SchedulerStats(R, 0, 1000, 2000, 0, 0, 0, 12345, R), time.monotonic())


def bench(fn, reps: int) -> float:
    for _ in range(reps // 10):  # warmup
        fn()
    ts = []
    for _ in range(5):  # 5 repetitions of `reps` calls, median per call
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        ts.append((time.perf_counter() - t0) / reps)
    return statistics.median(ts)


def echo(addr_in: str, addr_out: str, n: int) -> None:
    ctx = zmq.Context()
    pull = ctx.socket(zmq.PULL)
    pull.connect(addr_in)
    push = ctx.socket(zmq.PUSH)
    push.connect(addr_out)
    dec = msgspec.msgpack.Decoder(CoreOutput)
    enc = msgspec.msgpack.Encoder()
    for _ in range(n):
        push.send(enc.encode(dec.decode(pull.recv(copy=False).buffer)), copy=False)


def round_trip(msg, n: int = 3000) -> dict:
    d = tempfile.mkdtemp(prefix="ipcbench-")
    a, b = f"ipc://{d}/a", f"ipc://{d}/b"
    ctx = zmq.Context()
    push = ctx.socket(zmq.PUSH)
    push.bind(a)
    pull = ctx.socket(zmq.PULL)
    pull.bind(b)
    p = multiprocessing.get_context("spawn").Process(target=echo, args=(a, b, n))
    p.start()
    enc = msgspec.msgpack.Encoder()
    dec = msgspec.msgpack.Decoder(CoreOutput)
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        push.send(enc.encode(msg), copy=False)
        dec.decode(pull.recv(copy=False).buffer)
        if i >= n // 10:  # the first 10% are warmup (connection setup, caches)
            ts.append(time.perf_counter() - t0)
    p.join()
    ts.sort()
    return {"median_us": statistics.median(ts) * 1e6, "p99_us": ts[int(0.99 * len(ts))] * 1e6}


def main():
    enc = msgspec.msgpack.Encoder()
    dec = msgspec.msgpack.Decoder(CoreOutput)
    rows = []
    for R in (1, 16, 64):
        for lp in (None, 5):
            msg = make_msg(R, lp)
            data = enc.encode(msg)
            pdata = pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)
            reps = 20000 // R
            row = {
                "R": R, "logprobs": lp, "msgpack_bytes": len(data), "pickle_bytes": len(pdata),
                "msgspec_encode_us": bench(lambda: enc.encode(msg), reps) * 1e6,
                "msgspec_decode_us": bench(lambda: dec.decode(data), reps) * 1e6,
                "pickle_dumps_us": bench(lambda: pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL), reps) * 1e6,
                "pickle_loads_us": bench(lambda: pickle.loads(pdata), reps) * 1e6,
            }
            row.update({f"rtt_{k}": v for k, v in round_trip(msg).items()})
            rows.append(row)
            print(f"R={R:3d} logprobs={str(lp):4s} {len(data):6d} B (pickle {len(pdata):6d} B) | "
                  f"msgspec enc {row['msgspec_encode_us']:6.1f} dec {row['msgspec_decode_us']:6.1f} us | "
                  f"pickle dumps {row['pickle_dumps_us']:6.1f} loads {row['pickle_loads_us']:6.1f} us | "
                  f"round trip median {row['rtt_median_us']:6.1f} p99 {row['rtt_p99_us']:6.1f} us", flush=True)
    out = Path(__file__).parent / "results" / "ipc_phase5.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
