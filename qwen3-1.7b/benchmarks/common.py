"""Shared helpers for every benchmark: GPU timing and an environment snapshot.

Measurement rules of this project (../CLAUDE.md section 7): warmup, synchronize,
at least 5 repetitions, report the median, record the power mode.
"""

import datetime as _dt
import statistics
import subprocess
from typing import Callable

import torch


def gpu_time_ms(fn: Callable[[], object], warmup: int = 3, reps: int = 20) -> list[float]:
    """Run `fn` `reps` times and return each run's GPU time in milliseconds.

    Why CUDA events and not time.perf_counter():
    PyTorch launches GPU work asynchronously; the Python call returns long before the
    GPU finishes. Events are timestamps recorded *by the GPU itself* in its command
    stream, so end.elapsed_time(start) is the real GPU execution time.
    """
    assert reps >= 5, "project rule: at least 5 repetitions"
    for _ in range(warmup):         # first runs pay for JIT compile, clock ramp-up, allocator
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()           # wait until the GPU has passed the `end` timestamp
        times.append(start.elapsed_time(end))
    return times


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def env_snapshot() -> dict:
    """Everything that can change a benchmark number, recorded next to the number."""
    props = torch.cuda.get_device_properties(0)
    smi = _run([
        "nvidia-smi",
        "--query-gpu=driver_version,enforced.power.limit,temperature.gpu,clocks.sm,clocks.mem",
        "--format=csv,noheader,nounits",
    ]).split(", ")
    keys = ["driver", "gpu_power_limit_w", "gpu_temp_c", "sm_clock_mhz", "mem_clock_mhz"]
    return {
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "gpu": props.name,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        # Laptop power profile (power-saver / balanced / performance) changes the GPU power cap.
        "power_profile": _run(["powerprofilesctl", "get"]),
        **dict(zip(keys, smi)),
    }


def theoretical_bandwidth_gbs() -> float:
    """Datasheet-style peak: bus width (bytes) x memory clock x 2 (double data rate).

    For this GPU: 128 bit / 8 = 16 bytes, x 12001 MHz x 2 = ~384 GB/s.
    Real kernels never reach it; the measured value is what we use as the roofline.
    """
    p = torch.cuda.get_device_properties(0)
    return (p.memory_bus_width / 8) * (p.memory_clock_rate * 1e3) * 2 / 1e9
