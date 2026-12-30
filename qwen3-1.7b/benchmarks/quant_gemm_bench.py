"""GEMM speed of each weight format on this GPU (phase 6, sub-step 1).

    uv run python benchmarks/quant_gemm_bench.py [--model Qwen3-4B-Instruct-2507-FP8]

For every fused linear shape of the model (from its config.json) and M = 1, 8, 64, 512 rows:

    bf16        cuBLAS (F.linear), today's engine
    fp8_block   FlashInfer gemm_fp8_nt_groupwise: 1x128 activation / 128x128 weight scales
                (the official Qwen FP8 format)
    fp8_tensor  torch._scaled_mm with one scale per tensor (cuBLASLt): NVIDIA's own FP8 GEMM,
                as a speed reference for what an FP8 tensor-core GEMM can do here
    w8a16       FlashInfer mm_bf16_fp8: FP8 weights, bf16 activations (weight-only)
    nvfp4       FlashInfer mm_fp4 (CUTLASS): NVFP4 weights and activations

Two timings: "eager" (one Python call per kernel, as in prefill) and "graph" (the calls
captured into a CUDA graph and replayed: GPU time only, as in our decode step). A wrapper
with heavy Python checks looks slow eager and is fine in a graph. Only the GEMM is timed: activation quantization is a separate kernel (sub-step 2), measured
by itself in the last table. Each call reads a different copy of the weight (copies rotate
through >= 256 MiB), so weights come from DRAM like in a real forward pass, not from the
32 MB L2. Median of 7 x 20 calls after 3 warmups. Every kernel's output is checked against
fp32 math on its own quantized operands before it is timed; a kernel that is refused or
wrong on this GPU is reported as n/a and never timed.

"GB/s" counts the weight bytes only (plus their scales): at M = 1 they are ~all the traffic,
so it is the number to compare with the 370.2 GB/s roofline. The "decode step" summary adds
up one token's GEMMs over all layers (num_hidden_layers x each shape), from the graph timings.

Writes benchmarks/results/quant_gemm_<model>.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import qengine  # noqa: E402,F401  (CUDA toolkit setup before flashinfer)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import flashinfer  # noqa: E402
from flashinfer import gemm as fi_gemm  # noqa: E402

from benchmarks.common import env_snapshot  # noqa: E402
from qengine.config import Qwen3Config  # noqa: E402
from qengine.quant import fp8, nvfp4  # noqa: E402
from qengine.quant.shapes import linear_shapes  # noqa: E402

ROOFLINE_GBS = 370.2  # phase 0, best read-only median
MS = (1, 8, 64, 512)
ROTATE_BYTES = 256 << 20


def timed_us(f, args_list, reps=7, n=20) -> float:
    for i in range(3):
        f(*args_list[i % len(args_list)])
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for i in range(n):
            f(*args_list[i % len(args_list)])
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / n * 1e3)
    return statistics.median(out)


def graph_us(f, args_list, reps=7) -> float:
    """GPU time per call with CPU overhead removed: n calls captured into one CUDA graph,
    replayed (the decode step of the engine runs as a CUDA graph too). Raises if the kernel
    cannot be captured."""
    n = max(20, len(args_list))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):                 # warm up off the capture stream (lazy init)
        for i in range(3):
            f(*args_list[i % len(args_list)])
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n):
            f(*args_list[i % len(args_list)])
    g.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / n * 1e3)
    del g
    return statistics.median(out)


def rel_err(y, ref) -> float:
    return ((y.float() - ref).norm() / ref.norm()).item()


def bench_shape(n: int, k: int):
    """Returns {format: {"bytes": weight bytes, "us": {M: time}}} for one (N, K)."""
    torch.manual_seed(n + k)
    w0 = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
    x_all = torch.randn(max(MS), k, device="cuda").to(torch.bfloat16)
    copies = lambda per_copy: max(2, -(-ROTATE_BYTES // per_copy))  # noqa: E731
    res = {}

    def run(name, nbytes, make_copy, call, reference):
        """make_copy() -> args tuple of one weight copy; call(x, *args) -> y; reference(x, args)."""
        try:
            args0 = make_copy()
            x = x_all[:64]
            err = rel_err(call(x, *args0), reference(x, args0))
            # Kernel arithmetic vs fp32 on the same operands: bf16 output rounding gives ~2^-9
            # relative; anything above 1e-2 means wrong layout/scale, not rounding.
            if not err < 1e-2:
                print(f"  {name}: WRONG on this GPU (rel err {err:.3e}), not timed", flush=True)
                return
            ws = [args0] + [make_copy() for _ in range(copies(nbytes) - 1)]
            res[name] = {"bytes": nbytes, "check_rel_err": err,
                         "us": {m: timed_us(lambda *a, m=m: call(x_all[:m], *a), ws) for m in MS}}
            try:
                res[name]["graph_us"] = {m: graph_us(lambda *a, m=m: call(x_all[:m], *a), ws) for m in MS}
            except Exception as e:
                print(f"  {name}: CUDA graph capture failed ({type(e).__name__}: {str(e).strip()[:100]})", flush=True)
            del ws
        except Exception as e:  # refused on sm_120, unsupported shape, ...
            print(f"  {name}: n/a ({type(e).__name__}: {str(e).strip().splitlines()[0][:110]})", flush=True)
        torch.cuda.empty_cache()

    # bf16 cuBLAS
    run("bf16", n * k * 2,
        lambda: (w0.clone(),),
        lambda x, w: F.linear(x, w),
        lambda x, a: x.float() @ a[0].float().T)

    # FP8 block-wise (official format). Activations are quantized once outside the timing.
    xq_all, xs_all = fp8.quantize_act(x_all)
    wq0, ws0 = fp8.quantize_weight(w0)
    fp8_ref = lambda x, a: fp8.dequantize_act(*fp8.quantize_act(x)) @ fp8.dequantize_weight(a[0], a[1]).T  # noqa: E731
    run("fp8_block", n * k + ws0.numel() * 4,
        lambda: (wq0.clone(), ws0.clone()),
        lambda x, wq, ws: fi_gemm.gemm_fp8_nt_groupwise(
            xq_all[: x.shape[0]], wq, xs_all[: x.shape[0]], ws, scale_major_mode="K", out_dtype=torch.bfloat16),
        fp8_ref)

    # FP8 per-tensor, cuBLASLt
    sw = (w0.float().abs().max() / fp8.FP8_MAX).reshape(())
    wt0 = (w0.float() / sw).to(fp8.FP8_DTYPE)
    sx = (x_all.float().abs().max() / fp8.FP8_MAX).reshape(())
    xt_all = (x_all.float() / sx).to(fp8.FP8_DTYPE)
    run("fp8_tensor", n * k,
        lambda: (wt0.clone(),),
        lambda x, wt: torch._scaled_mm(xt_all[: x.shape[0]], wt.T, scale_a=sx, scale_b=sw, out_dtype=torch.bfloat16),
        lambda x, a: (xt_all[: x.shape[0]].float() * sx) @ (a[0].float() * sw).T)

    # FP8 weight-only (W8A16): bf16 activations, FP8 weights with one scale
    alpha = sw.reshape(1).float()
    run("w8a16", n * k,
        lambda: (wt0.clone(),),
        lambda x, wt: fi_gemm.mm_bf16_fp8(x, wt.T, alpha, out_dtype=torch.bfloat16),
        lambda x, a: x.float() @ (a[0].float() * sw).T)

    # NVFP4 W4A4. Activations quantized once outside the timing.
    g_w = nvfp4.global_scale(w0.float().abs().max())
    g_a = nvfp4.global_scale(x_all.float().abs().max())
    b4, b_sf = nvfp4.quantize(w0, g_w)
    b_sf_sw = nvfp4.swizzle_128x4(b_sf)
    a4_all, _ = flashinfer.nvfp4_quantize(x_all, g_a, sfLayout=flashinfer.SfLayout.layout_128x4)
    alpha4 = (1.0 / (g_a * g_w)).float().reshape(1)
    a_by_m = {m: flashinfer.nvfp4_quantize(x_all[:m], g_a, sfLayout=flashinfer.SfLayout.layout_128x4)
              for m in set(MS) | {64}}

    def fp4_call(x, b, bsf):
        a4, asf = a_by_m[x.shape[0]]
        return flashinfer.mm_fp4(a4, b.T, asf, bsf.T, alpha4, torch.bfloat16, backend="cutlass")

    def fp4_ref(x, a):
        a4, asf_lin = flashinfer.nvfp4_quantize(x, g_a, sfLayout=flashinfer.SfLayout.layout_linear)
        return nvfp4.dequantize(a4, asf_lin.reshape(x.shape[0], -1), g_a) @ nvfp4.dequantize(a[0], b_sf, g_w).T

    run("nvfp4", n * k // 2 + b_sf.numel(), lambda: (b4.clone(), b_sf_sw.clone()), fp4_call, fp4_ref)
    del a4_all
    return res


def act_quant_us(k: int) -> dict:
    """Activation quantization kernels by themselves (they run before every quantized GEMM)."""
    out = {}
    x = torch.randn(max(MS), k, device="cuda").to(torch.bfloat16)
    g = nvfp4.global_scale(x.float().abs().max())
    for m in MS:
        xs = [(x[:m].clone(),) for _ in range(8)]
        out[m] = {"nvfp4_quantize": timed_us(lambda a: flashinfer.nvfp4_quantize(a, g), xs),
                  "nvfp4_quantize_graph": graph_us(lambda a: flashinfer.nvfp4_quantize(a, g), xs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3-1.7B")
    args = ap.parse_args()
    cfg = Qwen3Config.from_model_dir(ROOT / "models" / args.model)
    shapes = linear_shapes(cfg)
    L = cfg.num_hidden_layers
    env = env_snapshot()
    print(f"{args.model}: {L} layers, power profile {env['power_profile']}", flush=True)

    results = {}
    for name, (n, k) in shapes.items():
        print(f"{name} {n}x{k}", flush=True)
        results[name] = bench_shape(n, k)
        for fmt, r in results[name].items():
            for kind in ("us", "graph_us"):
                if kind not in r:
                    continue
                us = r[kind]
                gbs = r["bytes"] / (us[1] * 1e-6) / 1e9
                label = "eager" if kind == "us" else "graph"
                print(f"  {fmt:10s} {label} " + "  ".join(f"M={m}: {us[m]:7.1f} us" for m in MS)
                      + f"   M=1: {gbs:6.1f} GB/s = {gbs / ROOFLINE_GBS:5.1%} of roofline", flush=True)

    fmts = sorted({f for r in results.values() for f in r})
    step = {}
    for fmt in fmts:
        if all("graph_us" in results[s].get(fmt, {}) for s in shapes):
            step[fmt] = {m: L * sum(results[s][fmt]["graph_us"][m] for s in shapes) for m in MS}
            nbytes = L * sum(results[s][fmt]["bytes"] for s in shapes)
            floor = nbytes / ROOFLINE_GBS / 1e9 * 1e3
            print(f"decode-step GEMMs, CUDA graph ({L} layers, no lm_head) {fmt:10s}: " + "  ".join(
                f"M={m}: {step[fmt][m] / 1e3:6.2f} ms" for m in MS)
                + f"   M=1 floor {floor:5.2f} ms -> {floor / (step[fmt][1] / 1e3):5.1%}", flush=True)
    aq = act_quant_us(cfg.hidden_size)
    print("nvfp4_quantize alone, K = hidden: " + "  ".join(
        f"M={m}: eager {aq[m]['nvfp4_quantize']:.1f} / graph {aq[m]['nvfp4_quantize_graph']:.1f} us" for m in MS))

    out = ROOT / "benchmarks" / "results" / f"quant_gemm_{args.model}.json"
    out.write_text(json.dumps({"env": env, "model": args.model, "roofline_gbs": ROOFLINE_GBS,
                               "shapes": shapes, "results": results, "decode_step_us": step,
                               "act_quant_us": aq}, indent=1))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
