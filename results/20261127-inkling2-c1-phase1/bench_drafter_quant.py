"""Step 1.3 microbenchmark: verify accuracy, bandwidth, and XPU Graph capture of
vllm_xpu_kernels int4_gemm_w4a16 (group-32) and fp8_gemm_w8a16 (per-channel)
across all 7 Inkling 2 Mini DSpark drafter GEMM shapes at C1, C8, and C32.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import vllm_xpu_kernels._xpu_C  # noqa: F401


def bench_xpu(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.xpu.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


@torch.no_grad()
def quantize_w4_g32(w_bf16: torch.Tensor, group_size: int = 32):
    """Pack [N, K] bf16 -> qweight [K//8, N] (NT view of [N, K//8] int32), scales [K//g, N] bf16, qzeros [1] int8."""
    N, K = w_bf16.shape
    assert K % group_size == 0 and group_size % 8 == 0
    device = w_bf16.device
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=device)
    qweight_ct = torch.empty((N, K // 8), dtype=torch.int32, device=device)
    scales_nk = torch.empty((N, K // group_size), dtype=torch.bfloat16, device=device)
    deq_ref = torch.empty((N, K), dtype=torch.bfloat16, device=device)

    chunk = 8192
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        x = w_bf16[s:e].float().view(e - s, K // group_size, group_size)
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q_signed = torch.clamp(torch.round(x / sc), -7, 7)
        deq_ref[s:e].copy_((q_signed * sc).view(e - s, K).to(torch.bfloat16))
        scales_nk[s:e].copy_(sc.squeeze(-1).to(torch.bfloat16))
        q_u4 = (q_signed + 8).to(torch.int32).view(e - s, K // 8, 8)
        qweight_ct[s:e].copy_((q_u4 << shifts).sum(dim=-1, dtype=torch.int32))

    qweight = qweight_ct.t()  # [K//8, N] NT view
    scales = scales_nk.t().contiguous()  # [K//g, N]
    qzeros = torch.tensor([8], dtype=torch.int8, device=device)
    return qweight, scales, qzeros, deq_ref


@torch.no_grad()
def quantize_w8_fp8(w_bf16: torch.Tensor):
    """Pack [N, K] bf16 -> qweight [K, N] (NT view of [N, K] fp8), scales [1, N] fp32."""
    N, K = w_bf16.shape
    device = w_bf16.device
    q_nk = torch.empty((N, K), dtype=torch.float8_e4m3fn, device=device)
    sc_n = torch.empty((N, 1), dtype=torch.float32, device=device)
    deq_ref = torch.empty((N, K), dtype=torch.bfloat16, device=device)

    chunk = 8192
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        x = w_bf16[s:e].float()
        sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
        q = (x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        q_nk[s:e].copy_(q)
        sc_n[s:e].copy_(sc)
        deq_ref[s:e].copy_((q.float() * sc).to(torch.bfloat16))

    return q_nk.t(), sc_n.t().contiguous(), deq_ref


def main():
    device = torch.device("xpu:0")
    torch.manual_seed(42)

    # First verify correctness + graph capture on a representative shape (with and without bias)
    print("=== ACCURACY & XPU GRAPH CAPTURE CHECK ===", flush=True)
    for N, K, has_bias in [(2304, 2304, False), (201024, 256, True), (201024, 2304, False)]:
        w = (torch.randn(N, K, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        x = (torch.randn(6, K, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        bias = (torch.randn(N, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16) if has_bias else None

        qw4, sc4, zp4, deq4 = quantize_w4_g32(w, 32)
        out_w4 = torch.ops._xpu_C.int4_gemm_w4a16(x, qw4, bias, sc4, zp4, 32, None)
        ref_w4 = torch.mm(x, deq4.t()) + (bias if bias is not None else 0)
        err_w4 = (out_w4.float() - ref_w4.float()).abs().max().item()
        rel_w4 = err_w4 / (ref_w4.float().abs().max().item() + 1e-6)

        qw8, sc8, deq8 = quantize_w8_fp8(w)
        out_w8 = torch.ops._xpu_C.fp8_gemm_w8a16(x, qw8, sc8, bias)
        ref_w8 = torch.mm(x, deq8.t()) + (bias if bias is not None else 0)
        err_w8 = (out_w8.float() - ref_w8.float()).abs().max().item()
        rel_w8 = err_w8 / (ref_w8.float().abs().max().item() + 1e-6)

        # Test XPUGraph capture for both
        g4_ok = g8_ok = False
        try:
            g = torch.xpu.XPUGraph()
            s = torch.xpu.Stream()
            s.wait_stream(torch.xpu.current_stream())
            with torch.xpu.stream(s):
                _ = torch.ops._xpu_C.int4_gemm_w4a16(x, qw4, bias, sc4, zp4, 32, None)
            torch.xpu.current_stream().wait_stream(s)
            with torch.xpu.graph(g):
                g_out4 = torch.ops._xpu_C.int4_gemm_w4a16(x, qw4, bias, sc4, zp4, 32, None)
            g.replay()
            torch.xpu.synchronize()
            g4_ok = torch.equal(g_out4, out_w4)
        except Exception as exc:
            print(f"  W4 graph error ({N},{K}): {exc}", flush=True)

        try:
            g = torch.xpu.XPUGraph()
            s = torch.xpu.Stream()
            s.wait_stream(torch.xpu.current_stream())
            with torch.xpu.stream(s):
                _ = torch.ops._xpu_C.fp8_gemm_w8a16(x, qw8, sc8, bias)
            torch.xpu.current_stream().wait_stream(s)
            with torch.xpu.graph(g):
                g_out8 = torch.ops._xpu_C.fp8_gemm_w8a16(x, qw8, sc8, bias)
            g.replay()
            torch.xpu.synchronize()
            g8_ok = torch.equal(g_out8, out_w8)
        except Exception as exc:
            print(f"  W8 graph error ({N},{K}): {exc}", flush=True)

        print(
            f"  shape=({N:6d},{K:4d}) bias={str(has_bias):5s} | "
            f"W4 max_err={err_w4:.4f} (rel={rel_w4:.4f}) graph={g4_ok} | "
            f"W8 max_err={err_w8:.4f} (rel={rel_w8:.4f}) graph={g8_ok}",
            flush=True,
        )
        del w, x, bias, qw4, sc4, zp4, deq4, qw8, sc8, deq8
        torch.xpu.empty_cache()

    # Now benchmark all 7 exact drafter shapes across C1, C8, C32
    # (name, N, K, has_bias, calls_per_step, M_c1, M_c8, M_c32)
    shapes = [
        ("lm_head",     201024, 2304, False, 1, 6, 24,  96),
        ("fold_weight", 201024,  256, True,  6, 1,  8,  32),  # 6 calls at C1 (k=6), 3 at C8/C32
        ("qkv_proj",      5120, 2304, False, 3, 8, 64, 256),
        ("kv_proj_ctx",   2048, 2304, False, 3, 8, 64, 256),
        ("o_proj",        2304, 3072, False, 3, 8, 64, 256),
        ("gate_up_proj", 18432, 2304, False, 3, 8, 64, 256),
        ("down_proj",     2304, 9216, False, 3, 8, 64, 256),
    ]

    print("\n=== PER-SHAPE LATENCY & EFFECTIVE BW (us) ===", flush=True)
    rows = []
    totals = {reg: {"bf16": 0.0, "w8": 0.0, "w4": 0.0} for reg in ("C1", "C8", "C32")}
    for name, N, K, has_bias, calls_c1, m_c1, m_c8, m_c32 in shapes:
        w = (torch.randn(N, K, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        bias = (torch.randn(N, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16) if has_bias else None
        qw4, sc4, zp4, _ = quantize_w4_g32(w, 32)
        qw8, sc8, _ = quantize_w8_fp8(w)
        bytes_bf16 = N * K * 2
        bytes_w8 = N * K * 1
        bytes_w4 = N * K // 2 + N * (K // 32) * 2

        for reg, M, calls in [
            ("C1", m_c1, calls_c1),
            ("C8", m_c8, 3 if name == "fold_weight" else calls_c1),
            ("C32", m_c32, 3 if name == "fold_weight" else calls_c1),
        ]:
            x = (torch.randn(M, K, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            if has_bias:
                t_bf16 = bench_xpu(lambda: torch.addmm(bias, x, w.t()))
            else:
                t_bf16 = bench_xpu(lambda: torch.mm(x, w.t()))
            t_w8 = bench_xpu(lambda: torch.ops._xpu_C.fp8_gemm_w8a16(x, qw8, sc8, bias))
            t_w4 = bench_xpu(lambda: torch.ops._xpu_C.int4_gemm_w4a16(x, qw4, bias, sc4, zp4, 32, None))

            totals[reg]["bf16"] += t_bf16 * calls / 1000.0
            totals[reg]["w8"] += t_w8 * calls / 1000.0
            totals[reg]["w4"] += t_w4 * calls / 1000.0

            row = dict(
                reg=reg, name=name, M=M, N=N, K=K, calls=calls,
                bf16_us=round(t_bf16, 1), w8_us=round(t_w8, 1), w4_us=round(t_w4, 1),
                w8_speedup=round(t_bf16 / t_w8, 2), w4_speedup=round(t_bf16 / t_w4, 2),
                bf16_gbps=round(bytes_bf16 / (t_bf16 * 1e-6) / 1e9, 1),
                w8_gbps=round(bytes_w8 / (t_w8 * 1e-6) / 1e9, 1),
                w4_gbps=round(bytes_w4 / (t_w4 * 1e-6) / 1e9, 1),
            )
            rows.append(row)
            print(
                f"  {reg:3s} {name:12s} M={M:3d} ({calls}x): "
                f"BF16={t_bf16:6.1f}us ({row['bf16_gbps']:5.1f}GB/s) | "
                f"W8={t_w8:6.1f}us ({row['w8_gbps']:5.1f}GB/s, {row['w8_speedup']:.2f}x) | "
                f"W4={t_w4:6.1f}us ({row['w4_gbps']:5.1f}GB/s, {row['w4_speedup']:.2f}x)",
                flush=True,
            )
        del w, bias, qw4, sc4, zp4, qw8, sc8
        torch.xpu.empty_cache()

    print("\n=== TOTAL DRAFTER GEMM STEP TIME (ms/step) ===", flush=True)
    for reg, vals in totals.items():
        b, w8, w4 = vals["bf16"], vals["w8"], vals["w4"]
        print(
            f"  {reg:3s}: BF16={b:.3f} ms | W8={w8:.3f} ms (save {b-w8:+.3f} ms, {b/w8:.2f}x) | "
            f"W4={w4:.3f} ms (save {b-w4:+.3f} ms, {b/w4:.2f}x)",
            flush=True,
        )

    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(dict(rows=rows, totals=totals), indent=2) + "\n")


if __name__ == "__main__":
    main()
