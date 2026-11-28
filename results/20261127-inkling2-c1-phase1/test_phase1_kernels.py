"""On-device unit test & microbenchmark for Phase 1 kernels:
  1. Triton coalesced W4-g32 GEMV for K=256 fold_weight (M=1, 2, 4, 8) vs oneDNN int4_gemm_w4a16 & BF16
  2. Fused drafter RMSNorm & fused_add_rms_norm_ vs PyTorch _RMSNorm
"""
import statistics
import time
import torch
from vllm_inkling2_xpu.ops.draft_quant import QuantizedDraftWeight, w4_g32_gemv_k256
from vllm_inkling2_xpu.ops.norm import fused_add_rms_norm_, rms_norm


def bench_xpu(fn, warmup=10, iters=60):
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


def test_fold_gemv():
    device = torch.device("xpu:0")
    N, K = 201024, 256
    torch.manual_seed(42)
    w = (torch.randn(N, K, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    bias = (torch.randn(N, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    qw = QuantizedDraftWeight.from_bf16(w, "w4", enable_k256_gemv=True)
    bytes_w4 = N * K // 2 + N * (K // 32) * 2 + N * 2

    for M in (1, 2, 4, 8):
        x = (torch.randn(M, K, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        ref = torch.ops._xpu_C.int4_gemm_w4a16(x, qw.qweight, bias, qw.scales, qw.qzeros, 32, None)
        out = w4_g32_gemv_k256(x, qw.qw_kn, qw.scales, bias)
        torch.xpu.synchronize()
        max_err = (out.float() - ref.float()).abs().max().item()
        assert max_err < 0.05, f"fold GEMV error too large at M={M}: {max_err}"

        # XPUGraph capture check
        g = torch.xpu.XPUGraph()
        s = torch.xpu.Stream()
        s.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(s):
            _ = w4_g32_gemv_k256(x, qw.qw_kn, qw.scales, bias)
        torch.xpu.current_stream().wait_stream(s)
        with torch.xpu.graph(g):
            g_out = w4_g32_gemv_k256(x, qw.qw_kn, qw.scales, bias)
        g.replay()
        torch.xpu.synchronize()
        assert torch.equal(g_out, out), f"XPUGraph replay mismatch at M={M}"

        t_bf16 = bench_xpu(lambda: torch.addmm(bias, x, w.t()))
        t_onednn = bench_xpu(lambda: torch.ops._xpu_C.int4_gemm_w4a16(x, qw.qweight, bias, qw.scales, qw.qzeros, 32, None))
        t_triton = bench_xpu(lambda: w4_g32_gemv_k256(x, qw.qw_kn, qw.scales, bias))
        bw_triton = bytes_w4 / (t_triton * 1e-6) / 1e9
        print(
            f"fold_gemv M={M}: BF16={t_bf16:6.1f}us | oneDNN_W4={t_onednn:6.1f}us | "
            f"Triton_W4={t_triton:6.1f}us ({bw_triton:5.1f} GB/s, {t_bf16/t_triton:.2f}x vs BF16, {t_onednn/t_triton:.2f}x vs oneDNN) "
            f"| max_err={max_err:.4f} graph=True",
            flush=True,
        )


def test_fused_norm():
    device = torch.device("xpu:0")
    eps = 1e-6
    for rows, hidden in ((8, 2304), (64, 2304), (256, 2304), (64, 128)):
        torch.manual_seed(rows + hidden)
        x0 = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
        r0 = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16)
        w = torch.randn(hidden, device=device, dtype=torch.bfloat16)

        # Reference PyTorch _RMSNorm (no residual)
        y_ref = (x0.float() * torch.rsqrt(x0.float().square().mean(dim=-1, keepdim=True) + eps) * w.float()).to(x0.dtype)
        y_tri = rms_norm(x0, w, eps)
        err_nores = (y_ref.float() - y_tri.float()).abs().max().item()
        assert err_nores <= 0.02, f"rms_norm err={err_nores}"

        # Reference PyTorch _RMSNorm (with residual)
        x_ref, r_ref = x0.clone(), r0.clone()
        y = x_ref.float() + r_ref.float()
        r_ref.copy_(y)
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps) * w.float()
        x_ref.copy_(y)

        x_tri, r_tri = x0.clone(), r0.clone()
        fused_add_rms_norm_(x_tri, r_tri, w, eps)
        torch.xpu.synchronize()
        err_r = (r_ref.float() - r_tri.float()).abs().max().item()
        err_x = (x_ref.float() - x_tri.float()).abs().max().item()
        assert err_r == 0.0 and err_x <= 0.02, f"fused_add_rms_norm err_r={err_r}, err_x={err_x}"

        def run_pt():
            y = x0.float() + r0.float()
            r_ref.copy_(y)
            y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps) * w.float()
            x_ref.copy_(y)

        t_pt = bench_xpu(run_pt)
        t_tri = bench_xpu(lambda: fused_add_rms_norm_(x_tri, r_tri, w, eps))
        print(
            f"fused_norm ({rows:3d},{hidden:4d}): pt={t_pt:6.1f}us | triton={t_tri:6.1f}us ({t_pt/t_tri:.2f}x) | err_r={err_r:.4f} err_x={err_x:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    test_fold_gemv()
    test_fused_norm()
    print("ALL PHASE 1 UNIT TESTS PASSED", flush=True)
