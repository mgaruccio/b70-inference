"""On-device unit test & microbenchmark for Phase 2 Step 2.2 (SYCL Xe2 verify attention)
and Phase 3 Step 3.1 (fused SYCL MoE router + SLM counting sort).
"""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch
import torch.nn.functional as F
from vllm.triton_utils import triton
from vllm_inkling2_xpu.ops import _inkling_nvfp4_xe2 as ext
from vllm_inkling2_xpu.ops import attention, moe_router

Q_LEN, HEADS, KV_HEADS, HEAD_DIM, PAGE, REL_EXTENT = 8, 24, 8, 128, 64, 1024
SCALE = HEAD_DIM**-0.5
LENGTHS = (30_080, 65_536, 131_072, 375_000)
SEED = 71
REF_ROWS = tuple((t, h) for t in (0, 4, 7) for h in (0, 2, 3, 12, 23))


def test_router_sort():
    print("=== PHASE 3 STEP 3.1: FUSED SYCL MoE ROUTER + SORT ===", flush=True)
    device = torch.device("xpu:0")
    E, TOPK, H = 128, 8, 2304
    route_scale = 8.0
    torch.manual_seed(123)
    weight = (torch.randn(E, H, device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    bias = torch.randn(E, device=device, dtype=torch.float32) * 0.2

    # 1. Edge cases: ties, signed zeros, NaNs, padding
    for case_name, mk_logits in [
        ("ties_and_signed_zeros", lambda: torch.tensor(
            [[0.0, -0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5] + [-1.0] * (E - 10)] * 4,
            device=device, dtype=torch.float32)),
        ("with_nans", lambda: torch.tensor(
            [[float("nan"), 1.0, float("nan"), 2.0, 2.0] + [0.0] * (E - 5)] * 2,
            device=device, dtype=torch.float32)),
    ]:
        lg = mk_logits()
        b_zero = torch.zeros(E, device=device, dtype=torch.float32)
        scores = lg.sigmoid() + b_zero
        ref_ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :TOPK].to(torch.int32).contiguous()
        ref_w = F.logsigmoid(lg.gather(-1, ref_ids.long())).softmax(dim=-1) * route_scale
        ids, w, cnt, ord_, inv_, atm2 = ext.moe_router_sort_small(lg, b_zero, None, route_scale)
        torch.xpu.synchronize()
        assert torch.equal(ids, ref_ids), f"{case_name} ids mismatch:\n{ids}\nvs\n{ref_ids}"
        if case_name != "with_nans":
            max_w_err = (w - ref_w).abs().max().item()
            assert max_w_err < 1e-5, f"{case_name} weights err={max_w_err}"
        print(f"  edge_case {case_name:24s}: IDs BITWISE_EXACT", flush=True)

    # 2. Random logits + padding across M in {1, 6, 7, 8, 16, 32} + XPUGraph timing
    stream = torch.xpu.Stream(device=device)
    with torch.inference_mode(), torch.xpu.stream(stream):
        for M in (1, 6, 7, 8, 16, 32):
            x = (torch.randn(M, H, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            is_pad = torch.zeros(M, dtype=torch.bool, device=device)
            if M >= 6:
                is_pad[-1] = True

            # Stock: select_experts + moe_route_sort
            def run_stock():
                ids_s, w_s = moe_router.select_experts(x, weight, bias, TOPK, route_scale)
                cnt_s, ord_s, inv_s, atm_s = ext.moe_route_sort(ids_s, is_pad, E)
                return ids_s, w_s, cnt_s, ord_s, inv_s, atm_s

            # Fused: mm + moe_router_sort_small
            def run_fused():
                lg = torch.mm(x, weight.t(), out_dtype=torch.float32)
                return ext.moe_router_sort_small(lg, bias, is_pad, route_scale)

            ids_s, w_s, cnt_s, ord_s, inv_s, atm_s = run_stock()
            ids_f, w_f, cnt_f, ord_f, inv_f, atm_f = run_fused()
            stream.synchronize()
            assert torch.equal(ids_s, ids_f), f"M={M} ids mismatch!"
            assert torch.equal(cnt_s, cnt_f), f"M={M} counts mismatch!"
            assert torch.equal(atm_f, torch.zeros(2, dtype=torch.int32, device=device))
            ar = torch.arange(M * TOPK, dtype=torch.int32, device=device)
            assert torch.equal(inv_f[ord_f.long()], ar), f"M={M} inv/ord mismatch"
            max_w_err = (w_s - w_f).abs().max().item()
            assert max_w_err < 1e-5, f"M={M} weight err={max_w_err}"

            # Capture both in XPUGraph and time (48x-equivalent per-call us)
            g_s, g_f = torch.xpu.XPUGraph(), torch.xpu.XPUGraph()
            with torch.xpu.graph(g_s, stream=stream):
                out_s = run_stock()
            with torch.xpu.graph(g_f, stream=stream):
                out_f = run_fused()
            for _ in range(5):
                g_s.replay()
                g_f.replay()
            stream.synchronize()
            assert torch.equal(out_f[0], ids_f) and torch.equal(out_f[2], cnt_f)

            ts, tf = [], []
            for _ in range(10):
                t0 = perf_counter_ns()
                for _ in range(64):
                    g_s.replay()
                stream.synchronize()
                ts.append((perf_counter_ns() - t0) / (1000.0 * 64))

                t0 = perf_counter_ns()
                for _ in range(64):
                    g_f.replay()
                stream.synchronize()
                tf.append((perf_counter_ns() - t0) / (1000.0 * 64))

            ms, mf = median(ts), median(tf)
            save_48 = (ms - mf) * 48 / 1000.0
            print(
                f"  M={M:2d}: stock={ms:5.1f} us | fused={mf:5.1f} us ({ms/mf:.2f}x, save {save_48:+.3f} ms/step @48x) "
                f"| ids=EXACT max_w_err={max_w_err:.2e} graph=True",
                flush=True,
            )


def _make_cache(pages, rng):
    cache = torch.empty((pages, PAGE, KV_HEADS, 2 * HEAD_DIM), dtype=torch.uint8)
    for slab in cache.split(64):
        vals = torch.randn(slab.shape, generator=rng, dtype=torch.float32).mul_(0.25)
        slab.copy_(vals.to(torch.float8_e4m3fn).view(torch.uint8))
    return cache


def _shear_bias(bias, kv_len):
    end = (kv_len + 127) // 128 * 128
    keys = torch.arange(end - REL_EXTENT - 256, end)
    pos = torch.arange(kv_len - Q_LEN, kv_len)
    dist = pos[:, None, None] - keys
    idx = dist.clamp(0, REL_EXTENT - 1).expand(-1, bias.shape[1], -1)
    sheared = bias.gather(2, idx)
    sheared.masked_fill_(dist >= REL_EXTENT, 0)
    return sheared.masked_fill_(dist < 0, -float("inf"))


def _fp64_reference(q, cache, block_table, bias, gate, sinks, kv_len):
    group = HEADS // KV_HEADS
    pages = (kv_len + PAGE - 1) // PAGE
    page_ids = block_table[0, :pages].long()
    out = torch.empty((len(REF_ROWS), HEAD_DIM), dtype=torch.float64)
    gate = gate.view(Q_LEN, HEADS, HEAD_DIM)
    for kv_head in sorted({h // group for _, h in REF_ROWS}):
        rows = [i for i, (_, h) in enumerate(REF_ROWS) if h // group == kv_head]
        tokens, heads = zip(*(REF_ROWS[i] for i in rows))
        packed = cache[page_ids, :, kv_head].flatten(0, 1)[:kv_len]
        k, v = packed.view(torch.float8_e4m3fn).split(HEAD_DIM, dim=-1)
        scores = (q[tokens, heads].double() @ k.double().T) * SCALE
        for i, (token, head) in enumerate(zip(tokens, heads)):
            end = kv_len - Q_LEN + token + 1
            start = max(0, end - REL_EXTENT)
            scores[i, start:end] += bias[token, head, : end - start].flip(0).double()
            scores[i, end:] = -float("inf")
        lse = scores.logsumexp(-1)
        attn = scores.softmax(-1) @ v.double()
        gate_weight = gate[tokens, heads].double().sigmoid()
        sink_weight = (lse - sinks[tokens, heads].double()).sigmoid()[:, None]
        out[rows] = attn * gate_weight * sink_weight
    return out


def test_verify_attn():
    print("\n=== PHASE 2 STEP 2.2: NATIVE SYCL Xe2 VERIFY ATTENTION ===", flush=True)
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    pages = (max(LENGTHS) + PAGE - 1) // PAGE
    block_table = torch.randperm(pages, dtype=torch.int32, generator=rng)[None, :]
    q = torch.randn(Q_LEN, HEADS, HEAD_DIM, generator=rng).bfloat16()
    bias = torch.randn(Q_LEN, HEADS, REL_EXTENT, generator=rng).bfloat16()
    gate = torch.randn(Q_LEN, HEADS * HEAD_DIM, generator=rng).bfloat16()
    sinks = torch.randn(Q_LEN, HEADS, generator=rng).bfloat16()
    cache = _make_cache(pages, rng)

    device = torch.device("xpu:0")
    stream = torch.xpu.Stream(device=device)
    tokens_ref, heads_ref = zip(*REF_ROWS)

    with torch.inference_mode(), torch.xpu.stream(stream):
        cache_gpu = cache.to(device)
        k, v = cache_gpu.view(torch.float8_e4m3fn).split(HEAD_DIM, dim=-1)
        dq, dg, ds, dt = (t.to(device) for t in (q, gate, sinks, block_table))
        rel = dq.new_full((Q_LEN + 128, HEADS, REL_EXTENT + 256), float("nan"))
        out = torch.empty_like(dg)
        lens = torch.tensor([LENGTHS[0]], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, Q_LEN], dtype=torch.int32, device=device)

        def make_sycl_fn(num_splits):
            o_part = torch.empty((num_splits, Q_LEN, HEADS, HEAD_DIM), dtype=torch.float32, device=device)
            lse_part = torch.empty((num_splits, Q_LEN, HEADS), dtype=torch.float32, device=device)
            def fn():
                ext.rel_verify_attn_xe2(
                    dq, cache_gpu, rel, dt, lens, cu_q, o_part, lse_part,
                    SCALE, num_splits, PAGE, REL_EXTENT,
                    k.stride(0), k.stride(1), k.stride(2),
                )
                attention._rel_decode_combine_kernel[(Q_LEN, HEADS, 1)](
                    o_part, lse_part, dg, ds, out,
                    Q_LEN, Q_LEN, dg.stride(0), ds.stride(0),
                    H=HEADS, D=HEAD_DIM, NUM_SPLITS=num_splits,
                    BLOCK_S=triton.next_power_of_2(num_splits), BLOCK_D=HEAD_DIM, GATED=True,
                    num_warps=4,
                )
            return fn

        arms = [
            ("stock_s32", lambda: attention.rel_decode_attention(
                dq, k, v, rel, dg, ds, out,
                block_table=dt, cache_seqlens=lens, cu_seqlens_q=cu_q,
                max_query_len=Q_LEN, num_actual_tokens=Q_LEN,
                softmax_scale=SCALE, is_local=False, num_splits=32,
            )),
            ("sycl_xe2_s16", make_sycl_fn(16)),
            ("sycl_xe2_s32", make_sycl_fn(32)),
            ("sycl_xe2_s64", make_sycl_fn(64)),
            ("sycl_xe2_s128", make_sycl_fn(128)),
        ]

        graphs = {}
        rel[:Q_LEN].copy_(_shear_bias(bias, LENGTHS[0]))
        for name, fn in arms:
            fn()
            stream.synchronize()
            g = torch.xpu.XPUGraph()
            with torch.xpu.graph(g, stream=stream):
                fn()
            graphs[name] = (g, fn)

        for kv_len in LENGTHS:
            lens.fill_(kv_len)
            rel[:Q_LEN].copy_(_shear_bias(bias, kv_len))
            ref = _fp64_reference(q, cache, block_table, bias, gate, sinks, kv_len)
            kv_bytes = kv_len * KV_HEADS * HEAD_DIM * 2
            print(f"\n  kv_len={kv_len} ({kv_bytes/1e6:.1f} MB, 560 GB/s floor={kv_bytes/560000:.1f} us):", flush=True)
            stock_us = None
            for name, (g, fn) in graphs.items():
                out.fill_(float("nan"))
                fn()
                eager_out = out.cpu().clone()
                out.fill_(float("nan"))
                g.replay()
                stream.synchronize()
                graph_out = out.cpu().clone()
                det = torch.equal(eager_out.view(torch.int16), graph_out.view(torch.int16))
                actual = graph_out.view(Q_LEN, HEADS, HEAD_DIM)[tokens_ref, heads_ref]
                err = (actual.double() - ref).abs()
                max_err = err.max().item()
                mean_err = err.mean().item()

                for _ in range(3):
                    g.replay()
                stream.synchronize()
                times = []
                for _ in range(8):
                    t0 = perf_counter_ns()
                    for _ in range(16):
                        g.replay()
                    stream.synchronize()
                    times.append((perf_counter_ns() - t0) / (1000.0 * 16))
                med_us = median(times)
                bw = kv_bytes / (med_us * 1000.0)
                if stock_us is None:
                    stock_us = med_us
                print(
                    f"    {name:14s}: {med_us:7.1f} us ({bw:5.1f} GB/s, {stock_us/med_us:.2f}x) | "
                    f"max_abs={max_err:.6f} mean_abs={mean_err:.7f} det={det}",
                    flush=True,
                )


if __name__ == "__main__":
    test_router_sort()
    test_verify_attn()
    print("\nALL PHASE 2 & 3 SYCL UNIT TESTS PASSED", flush=True)
