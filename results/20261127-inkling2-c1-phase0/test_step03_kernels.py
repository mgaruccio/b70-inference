"""On-device unit test & microbenchmark for Step 0.3 prefill kernels:
  1. moe_route_sort at large prefill routes (16384 = 2048*8) vs PyTorch argsort fallback
  2. fused_swiglu_interleaved_vec vs scalar fused_swiglu_interleaved (bitwise equality + timing)
"""
import statistics
import time
import torch
from vllm_inkling2_xpu.ops import _inkling_nvfp4_xe2 as ext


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


def test_route_sort():
    device = torch.device("xpu:0")
    E = 128
    for tokens in (64, 512, 2048):
        topk = 8
        routes = tokens * topk
        torch.manual_seed(tokens)
        ids = torch.randint(0, E, (tokens, topk), dtype=torch.int32, device=device)
        is_pad = torch.zeros(tokens, dtype=torch.bool, device=device)
        is_pad[-3:] = True

        # Reference PyTorch fallback
        ids_m = ids.masked_fill(is_pad[:, None], E)
        flat = ids_m.reshape(-1).to(torch.int64)
        ref_counts_all = torch.zeros((E + 1,), dtype=torch.int32, device=device)
        ref_counts_all.scatter_add_(0, flat, torch.ones((routes,), dtype=torch.int32, device=device))
        ref_counts = ref_counts_all[:E]

        counts, order, inv_order, atm2 = ext.moe_route_sort(ids.contiguous(), is_pad, E)
        torch.xpu.synchronize()
        assert torch.equal(counts, ref_counts), f"counts mismatch at tokens={tokens}"
        assert torch.equal(atm2, torch.zeros(2, dtype=torch.int32, device=device))
        # Verify order / inv_order are exact inverses
        ar = torch.arange(routes, dtype=torch.int32, device=device)
        assert torch.equal(inv_order[order.long()], ar), "inv_order[order] != arange"
        assert torch.equal(order[inv_order.long()], ar), "order[inv_order] != arange"
        # Verify sorted expert IDs match prefix sums
        sorted_e = flat[order.long()]
        assert bool((sorted_e[1:] >= sorted_e[:-1]).all().item()), "not sorted by expert!"

        def run_pt():
            im = ids.masked_fill(is_pad[:, None], E)
            fl = im.reshape(-1).to(torch.int64)
            fl = torch.where(fl < 0, E, fl)
            o = torch.argsort(fl, stable=False)
            io = torch.empty_like(o)
            io.scatter_(0, o, torch.arange(routes, dtype=torch.int64, device=device))
            ca = torch.zeros((E + 1,), dtype=torch.int32, device=device)
            ca.scatter_add_(0, fl, torch.ones((routes,), dtype=torch.int32, device=device))
            return ca[:E], o, io

        def run_sycl():
            return ext.moe_route_sort(ids.contiguous(), is_pad, E)

        t_pt = bench_xpu(run_pt)
        t_sycl = bench_xpu(run_sycl)
        print(f"route_sort tokens={tokens:4d} (routes={routes:5d}): pt={t_pt:7.1f} us | sycl={t_sycl:7.1f} us | speedup={t_pt/t_sycl:.2f}x", flush=True)


def test_swiglu():
    device = torch.device("xpu:0")
    inter = 1152
    gate_cap, up_cap = 7.0, 7.0
    for rows in (64, 512, 4096, 16384):
        torch.manual_seed(rows)
        inp = (torch.randn(rows, inter * 2, device=device, dtype=torch.float32) * 3.0).to(torch.bfloat16)
        ref = ext.fused_swiglu_interleaved(inp, gate_cap, up_cap)
        vec = ext.fused_swiglu_interleaved_vec(inp, gate_cap, up_cap)
        torch.xpu.synchronize()
        assert torch.equal(ref, vec), f"SwiGLU mismatch at rows={rows}: max_diff={(ref.float()-vec.float()).abs().max().item()}"
        t_ref = bench_xpu(lambda: ext.fused_swiglu_interleaved(inp, gate_cap, up_cap))
        t_vec = bench_xpu(lambda: ext.fused_swiglu_interleaved_vec(inp, gate_cap, up_cap))
        bytes_rw = rows * inter * (4 + 2)
        bw_ref = bytes_rw / (t_ref * 1e-6) / 1e9
        bw_vec = bytes_rw / (t_vec * 1e-6) / 1e9
        print(
            f"swiglu     rows={rows:5d}: scalar={t_ref:7.1f} us ({bw_ref:5.1f} GB/s) | "
            f"vec8={t_vec:7.1f} us ({bw_vec:5.1f} GB/s) | speedup={t_ref/t_vec:.2f}x | BITWISE_EXACT",
            flush=True,
        )


if __name__ == "__main__":
    test_route_sort()
    test_swiglu()
    print("ALL STEP 0.3 UNIT TESTS PASSED", flush=True)
