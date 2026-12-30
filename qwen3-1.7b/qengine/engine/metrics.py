"""Serving metrics in Prometheus text format, written by hand (phase 5, sub-step 6).

No prometheus_client dependency: we need two metric types and the text format is simple.

    # TYPE qengine_time_to_first_token_seconds histogram
    qengine_time_to_first_token_seconds_bucket{le="0.01"} 3     <- observations <= 0.01 s
    qengine_time_to_first_token_seconds_bucket{le="+Inf"} 7     (buckets are cumulative)
    qengine_time_to_first_token_seconds_sum 0.412
    qengine_time_to_first_token_seconds_count 7

What is measured, and where: in the API process (AsyncLLM's output loop), at the moment an engine
output for the request is received. So the times include the engine step, the IPC hop and the
output loop, but not HTTP. This is what vLLM's frontend measures too; the client-side numbers of
benchmarks/serve_bench.py add the HTTP/SSE layer on top.

- TTFT: request arrival in AsyncLLM.generate -> first output token received.
- ITL (inter-token latency): time between two consecutive outputs of one request, observed once
  per output (each output carries one token today; with speculative decoding one output can
  carry several, and vLLM observes per output as well).
- E2E: arrival -> finished (including a stop-string finish in the API process).

Counters: prompt tokens (per engine request, prefix-cache hits included, as vLLM counts), generated
tokens, and finished requests by finish reason.
"""

from __future__ import annotations

from collections import Counter as _Counter

# vLLM's bucket edges, with finer edges below 10 ms for ITL: one decode step of this engine takes
# 5-10 ms, which vLLM's ITL buckets (first edge 10 ms) would not resolve.
TTFT_BUCKETS = (0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5,
                10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0)
ITL_BUCKETS = (0.002, 0.004, 0.006, 0.008, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075,
               0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0)
E2E_BUCKETS = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0,
               240.0, 480.0, 960.0, 1920.0, 7680.0)


class Histogram:
    def __init__(self, name: str, help_: str, buckets: tuple[float, ...]):
        self.name, self.help, self.buckets = name, help_, buckets
        self.counts = [0] * len(buckets)  # per bucket, not cumulative (made cumulative on render)
        self.sum = 0.0
        self.count = 0

    def observe(self, v: float) -> None:
        self.sum += v
        self.count += 1
        for i, edge in enumerate(self.buckets):
            if v <= edge:
                self.counts[i] += 1
                return
        # above the last edge: only in +Inf (= count)

    def render(self) -> list[str]:
        n = f"qengine_{self.name}"
        out = [f"# HELP {n} {self.help}", f"# TYPE {n} histogram"]
        cum = 0
        for edge, c in zip(self.buckets, self.counts):
            cum += c
            out.append(f'{n}_bucket{{le="{edge}"}} {cum}')
        # Full float precision (repr), like the official Prometheus client: a sum rounded to 1 µs
        # made "TTFT + ITLs <= e2e" (equal in truth when the last token ends the request) fail
        # by one rounding step once differences of two scrapes were taken (phase 6).
        out += [f'{n}_bucket{{le="+Inf"}} {self.count}', f"{n}_sum {self.sum!r}", f"{n}_count {self.count}"]
        return out


class ServingMetrics:
    def __init__(self):
        self.ttft = Histogram("time_to_first_token_seconds", "Arrival to first output token (API process).",
                              TTFT_BUCKETS)
        self.itl = Histogram("inter_token_latency_seconds", "Time between consecutive outputs of a request.",
                             ITL_BUCKETS)
        self.e2e = Histogram("e2e_request_latency_seconds", "Arrival to finish (API process).", E2E_BUCKETS)
        self.prompt_tokens = 0
        self.generation_tokens = 0
        self.finished: _Counter[str] = _Counter()

    def render(self) -> list[str]:
        out = []
        for name, help_, v in [("prompt_tokens_total", "Prompt tokens of engine requests.", self.prompt_tokens),
                               ("generation_tokens_total", "Generated tokens.", self.generation_tokens)]:
            out += [f"# HELP qengine_{name} {help_}", f"# TYPE qengine_{name} counter", f"qengine_{name} {v}"]
        out += ["# HELP qengine_request_success_total Finished requests by finish reason.",
                "# TYPE qengine_request_success_total counter"]
        out += [f'qengine_request_success_total{{finished_reason="{r}"}} {c}' for r, c in sorted(self.finished.items())]
        for h in (self.ttft, self.itl, self.e2e):
            out += h.render()
        return out
