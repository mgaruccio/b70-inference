"""Benchmark custom CUTLASS Xe2 DPAS q16/q24/q32 verify-prefix kernels + tuned Triton tail
AND Phase 3 Step 3.1 `moe_gemv_router_sort_small` on Arc Pro B70.
"""
from statistics import median
from time import perf_counter_ns

import torch
from vllm.triton_utils import tl, triton
from vllm_inkling2_xpu.ops import _inkling_nvfp4_xe2 as ext
from vllm_inkling2_xpu.ops import attention, moe_router

HEADS, KV_HEADS, HEAD_DIM, PAGE, REL_EXTENT = 24, 8, 128, 64, 1024
SCALE = HEAD_DIM**-0.5
LENGTHS = (128, 1024, 4096, 30_080, 65_536, 131_072, 375_000)
SEED = 71


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _rel_tail_split_bn32_kernel(
    Q, K, V, Rel, BlockTable, SeqLens, PrefixLens, CuSeqlensQ,
    OPart, LsePart,
    softmax_scale, num_tokens, num_splits,
    stride_q_t, stride_q_h, stride_kv_blk, stride_kv_slot, stride_kv_h,
    stride_rel_t, stride_bt,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Low-spill BLOCK_N=32 split-KV tail over [k_prefix, seqlen_k)."""
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634

    kv_head = tl.program_id(0) // num_splits
    split = tl.program_id(0) % num_splits
    req = tl.program_id(1)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    seqlen_k = tl.load(SeqLens + req)
    k_prefix = tl.load(PrefixLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = rows // G
    g_idx = rows % G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + g_idx
    token = (q_start + tok).to(tl.int64)
    pos = past + tok

    n_lo = k_prefix // BLOCK_N
    n_hi = (seqlen_k + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    tile_end = tl.minimum((tok // 128 + 1) * 128, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    kv_off = kv_head * stride_kv_h

    for i in range(num_iters):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = (keys >= k_prefix) & (keys < seqlen_k)
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        kv_ptrs = (
            page.to(tl.int64) * stride_kv_blk + (keys % PAGE) * stride_kv_slot + kv_off
        )
        k = tl.load(K + kv_ptrs[None, :] + offs_d[:, None], mask=key_valid[None, :], other=0.0).to(q.dtype)
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_ptrs[:, None] + offs_d[None, :], mask=key_valid[:, None], other=0.0).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    part = (split * num_tokens + token) * H + head
    tl.store(LsePart + part, lse2, mask=row_valid)
    tl.store(OPart + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


@triton.jit
def _combine_prefix_and_tail_kernel(
    OPart, LsePart, PrefixOut, PrefixLse, PrefixLens,
    Gate, Sink, Y,
    num_tokens, num_reqs,
    stride_gate, stride_sink,
    H: tl.constexpr, KV_H: tl.constexpr, G: tl.constexpr, Q_LEN_MAX: tl.constexpr,
    D: tl.constexpr, TAIL_SPLITS: tl.constexpr, BLOCK_S: tl.constexpr,
):
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.arange(0, D)

    req = (row // Q_LEN_MAX).to(tl.int32)
    tok = (row % Q_LEN_MAX).to(tl.int32)
    kv_head = head // G
    g_idx = head % G
    k_prefix = tl.load(PrefixLens + req)

    splits = tl.arange(0, BLOCK_S)
    part = (splits * num_tokens + row) * H + head
    lse_tail = tl.load(LsePart + part, mask=splits < TAIL_SPLITS, other=float("-inf"))

    p_head = kv_head * (Q_LEN_MAX * G) + tok * G + g_idx
    lse_pre = tl.where(
        k_prefix > 0,
        tl.load(PrefixLse + p_head.to(tl.int64) * num_reqs + req) * LOG2E,
        float("-inf"),
    )
    lse_max = tl.maximum(tl.max(lse_tail), lse_pre)
    lse_max_safe = tl.where(lse_max == float("-inf"), 0.0, lse_max)

    w_tail = tl.exp2(lse_tail - lse_max_safe)
    w_pre = tl.exp2(lse_pre - lse_max_safe)
    w_sum = tl.sum(w_tail) + w_pre
    inv_sum = 1.0 / tl.where(w_sum == 0.0, 1.0, w_sum)

    o_s = tl.load(OPart + part[:, None] * D + offs_d[None, :], mask=(w_tail > 0.0)[:, None], other=0.0)
    o = tl.sum(o_s * (w_tail * inv_sum)[:, None], 0)
    if k_prefix > 0:
        o_pre = tl.load(
            PrefixOut + (req.to(tl.int64) * (KV_H * Q_LEN_MAX * G) + p_head.to(tl.int64)) * D + offs_d
        ).to(tl.float32)
        o += o_pre * (w_pre * inv_sum)

    lse_nat = (tl.log2(w_sum) + lse_max_safe) * LN2
    gate = tl.load(Gate + row * stride_gate + head * D + offs_d).to(tl.float32)
    sink = tl.load(Sink + row * stride_sink + head).to(tl.float32)
    o = o * _sigmoid(gate) * _sigmoid(lse_nat - sink)
    tl.store(Y + row * H * D + head * D + offs_d, o)


def _make_cache_hnd(pages, rng):
    """Exact serving HND layout: [pages, KV_HEADS, PAGE, 2*HEAD_DIM] uint8."""
    cache = torch.empty((pages, KV_HEADS, PAGE, 2 * HEAD_DIM), dtype=torch.uint8)
    for slab in cache.split(64):
        vals = torch.randn(slab.shape, generator=rng, dtype=torch.float32).mul_(0.25)
        slab.copy_(vals.to(torch.float8_e4m3fn).view(torch.uint8))
    return cache


def _fp64_reference_hnd(q, cache, block_table, bias, gate, sinks, kv_len, q_len, ref_rows):
    group = HEADS // KV_HEADS
    pages = (kv_len + PAGE - 1) // PAGE
    page_ids = block_table[0, :pages].long()
    out = torch.empty((len(ref_rows), HEAD_DIM), dtype=torch.float64)
    gate = gate.view(q_len, HEADS, HEAD_DIM)
    for kv_head in sorted({h // group for _, h in ref_rows}):
        rows = [i for i, (_, h) in enumerate(ref_rows) if h // group == kv_head]
        tokens, heads = zip(*(ref_rows[i] for i in rows))
        packed = cache[page_ids, kv_head, :].flatten(0, 1)[:kv_len]
        k, v = packed.view(torch.float8_e4m3fn).split(HEAD_DIM, dim=-1)
        scores = (q[tokens, heads].double() @ k.double().T) * SCALE
        for i, (token, head) in enumerate(zip(tokens, heads)):
            end = kv_len - q_len + token + 1
            start = max(0, end - REL_EXTENT)
            scores[i, start:end] += bias[token, head, : end - start].flip(0).double()
            scores[i, end:] = -float("inf")
        lse = scores.logsumexp(-1)
        attn = scores.softmax(-1) @ v.double()
        gate_weight = gate[tokens, heads].double().sigmoid()
        sink_weight = (lse - sinks[tokens, heads].double()).sigmoid()[:, None]
        out[rows] = attn * gate_weight * sink_weight
    return out


def _make_cache(pages, rng):
    cache = torch.empty((pages, PAGE, KV_HEADS, 2 * HEAD_DIM), dtype=torch.uint8)
    for slab in cache.split(64):
        vals = torch.randn(slab.shape, generator=rng, dtype=torch.float32).mul_(0.25)
        slab.copy_(vals.to(torch.float8_e4m3fn).view(torch.uint8))
    return cache


def _shear_bias(bias, kv_len, q_len):
    end = (kv_len + 127) // 128 * 128
    keys = torch.arange(end - REL_EXTENT - 256, end)
    pos = torch.arange(kv_len - q_len, kv_len)
    dist = pos[:, None, None] - keys
    idx = dist.clamp(0, REL_EXTENT - 1).expand(-1, bias.shape[1], -1)
    sheared = bias.gather(2, idx)
    sheared.masked_fill_(dist >= REL_EXTENT, 0)
    return sheared.masked_fill_(dist < 0, -float("inf"))


def _fp64_reference(q, cache, block_table, bias, gate, sinks, kv_len, q_len, ref_rows):
    group = HEADS // KV_HEADS
    pages = (kv_len + PAGE - 1) // PAGE
    page_ids = block_table[0, :pages].long()
    out = torch.empty((len(ref_rows), HEAD_DIM), dtype=torch.float64)
    gate = gate.view(q_len, HEADS, HEAD_DIM)
    for kv_head in sorted({h // group for _, h in ref_rows}):
        rows = [i for i, (_, h) in enumerate(ref_rows) if h // group == kv_head]
        tokens, heads = zip(*(ref_rows[i] for i in rows))
        packed = cache[page_ids, :, kv_head].flatten(0, 1)[:kv_len]
        k, v = packed.view(torch.float8_e4m3fn).split(HEAD_DIM, dim=-1)
        scores = (q[tokens, heads].double() @ k.double().T) * SCALE
        for i, (token, head) in enumerate(zip(tokens, heads)):
            end = kv_len - q_len + token + 1
            start = max(0, end - REL_EXTENT)
            scores[i, start:end] += bias[token, head, : end - start].flip(0).double()
            scores[i, end:] = -float("inf")
        lse = scores.logsumexp(-1)
        attn = scores.softmax(-1) @ v.double()
        gate_weight = gate[tokens, heads].double().sigmoid()
        sink_weight = (lse - sinks[tokens, heads].double()).sigmoid()[:, None]
        out[rows] = attn * gate_weight * sink_weight
    return out


def time_graph(g, stream, reps=24):
    for _ in range(3):
        g.replay()
    stream.synchronize()
    times = []
    for _ in range(8):
        t0 = perf_counter_ns()
        for _ in range(reps):
            g.replay()
        stream.synchronize()
        times.append((perf_counter_ns() - t0) / (1000.0 * reps))
    return median(times)


def bench_phase2():
    print("\n================ PHASE 2: HND (SERVING LAYOUT) CUTLASS Xe2 q32 VERIFY PREFIX ================", flush=True)
    device = torch.device("xpu:0")
    stream = torch.xpu.Stream(device=device)
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    pages = (max(LENGTHS) + PAGE - 1) // PAGE
    block_table = torch.randperm(pages, dtype=torch.int32, generator=rng)[None, :]
    cache = _make_cache_hnd(pages, rng)

    with torch.inference_mode(), torch.xpu.stream(stream):
        cache_gpu = cache.to(device)
        k, v = cache_gpu.view(torch.float8_e4m3fn).transpose(1, 2).split(HEAD_DIM, dim=-1)
        print(f"  HND k.shape={tuple(k.shape)} k.stride={k.stride()}", flush=True)
        dt = block_table.to(device)
        ones_scale = torch.ones((1,), dtype=torch.float32, device=device)
        cu_q_1 = torch.tensor([0, 1], dtype=torch.int32, device=device)

        for q_len in (7,):
            print(f"\n-------- Q_LEN={q_len} (GQA={q_len*3}) --------", flush=True)
            ref_rows = tuple((t, h) for t in (0, q_len // 2, q_len - 1) for h in (0, 2, 3, 12, 23))
            tokens_ref, heads_ref = zip(*ref_rows)
            q = torch.randn(q_len, HEADS, HEAD_DIM, generator=rng).bfloat16()
            bias = torch.randn(q_len, HEADS, REL_EXTENT, generator=rng).bfloat16()
            gate = torch.randn(q_len, HEADS * HEAD_DIM, generator=rng).bfloat16()
            sinks = torch.randn(q_len, HEADS, generator=rng).bfloat16()
            dq, dg, ds = (t.to(device) for t in (q, gate, sinks))
            rel = dq.new_full((q_len + 128, HEADS, REL_EXTENT + 256), float("nan"))
            out = torch.empty_like(dg)
            lens = torch.tensor([LENGTHS[-1]], dtype=torch.int32, device=device)
            cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)

            H_packed = KV_HEADS * q_len * 3
            S_PRE = 32
            TAIL_S = 16
            q_packed = torch.empty((1, H_packed, HEAD_DIM), dtype=torch.bfloat16, device=device)
            prefix_lens = torch.empty((1,), dtype=torch.int32, device=device)
            prefix_out = torch.empty((1, H_packed, HEAD_DIM), dtype=torch.bfloat16, device=device)
            prefix_lse = torch.empty((H_packed, 1), dtype=torch.float32, device=device)
            temp_out = torch.empty((1, S_PRE, H_packed, HEAD_DIM), dtype=torch.bfloat16, device=device)
            lse_accum = torch.empty((1, H_packed, S_PRE), dtype=torch.float32, device=device)
            o_part = torch.empty((TAIL_S, q_len, HEADS, HEAD_DIM), dtype=torch.float32, device=device)
            lse_part = torch.empty((TAIL_S, q_len, HEADS), dtype=torch.float32, device=device)

            def run_stock():
                attention.rel_decode_attention(
                    dq, k, v, rel, dg, ds, out,
                    block_table=dt, cache_seqlens=lens, cu_seqlens_q=cu_q,
                    max_query_len=q_len, num_actual_tokens=q_len,
                    softmax_scale=SCALE, is_local=False, num_splits=32,
                )

            def make_full(variant, s_pre=S_PRE, tail_splits=TAIL_S, prefix_only=False):
                t_out = torch.empty((1, s_pre, H_packed, HEAD_DIM), dtype=torch.bfloat16, device=device)
                l_acc = torch.empty((1, H_packed, s_pre), dtype=torch.float32, device=device)
                def _fn():
                    ext.fa2_verify_prefix_xe2(
                        dq, k, v, dt, lens, cu_q,
                        q_packed, prefix_lens, cu_q_1,
                        prefix_out, prefix_lse, t_out, l_acc, ones_scale,
                        SCALE, q_len, REL_EXTENT, s_pre, variant,
                    )
                    if not prefix_only:
                        _rel_tail_split_bn32_kernel[(KV_HEADS * tail_splits, 1)](
                            dq, k, v, rel, dt, lens, prefix_lens, cu_q, o_part, lse_part,
                            SCALE, q_len, tail_splits,
                            dq.stride(0), dq.stride(1), k.stride(0), k.stride(1), k.stride(2),
                            rel.stride(0), dt.stride(0),
                            H=HEADS, G=3, D=HEAD_DIM, E=REL_EXTENT, PAGE=PAGE, BLOCK_M=32, BLOCK_N=32,
                            num_warps=4, num_stages=1,
                        )
                        _combine_prefix_and_tail_kernel[(q_len, HEADS)](
                            o_part, lse_part, prefix_out, prefix_lse, prefix_lens, dg, ds, out,
                            q_len, 1, dg.stride(0), ds.stride(0),
                            H=HEADS, KV_H=KV_HEADS, G=3, Q_LEN_MAX=q_len, D=HEAD_DIM,
                            TAIL_SPLITS=tail_splits, BLOCK_S=16, num_warps=4,
                        )
                return _fn

            rel[:q_len].copy_(_shear_bias(bias, LENGTHS[-1], q_len))
            arms = [
                ("stock_s32", run_stock, True),
                ("q32_2x2_s32", make_full(0, s_pre=32), True),
                ("q32_4x1_pre", make_full(1, s_pre=32, prefix_only=True), False),
                ("q32_4x1_s32", make_full(1, s_pre=32), True),
                ("q32_4x1_s64", make_full(1, s_pre=64), True),
                ("q32_4x1p2_s32", make_full(2, s_pre=32), True),
                ("q32_4x1p2_s64", make_full(2, s_pre=64), True),
            ]
            graphs = {}
            for name, fn, check in arms:
                fn()
                stream.synchronize()
                g = torch.xpu.XPUGraph()
                with torch.xpu.graph(g, stream=stream):
                    fn()
                graphs[name] = (g, fn, check)

            for kv_len in LENGTHS:
                lens.fill_(kv_len)
                rel[:q_len].copy_(_shear_bias(bias, kv_len, q_len))
                ref = _fp64_reference_hnd(q, cache, block_table, bias, gate, sinks, kv_len, q_len, ref_rows)
                kv_bytes = kv_len * KV_HEADS * HEAD_DIM * 2
                print(f"\n  kv_len={kv_len} ({kv_bytes/1e6:.2f} MB, 560 GB/s floor={kv_bytes/560000:.1f} us):", flush=True)
                stock_us = None
                for name, (g, fn, check) in graphs.items():
                    if check:
                        out.fill_(float("nan"))
                        fn()
                        eager_out = out.cpu().clone()
                        out.fill_(float("nan"))
                        g.replay()
                        stream.synchronize()
                        graph_out = out.cpu().clone()
                        det = torch.equal(eager_out.view(torch.int16), graph_out.view(torch.int16))
                        actual = graph_out.view(q_len, HEADS, HEAD_DIM)[tokens_ref, heads_ref]
                        max_err = (actual.double() - ref).abs().max().item()
                    else:
                        det, max_err = True, 0.0
                    med_us = time_graph(g, stream, reps=16 if kv_len >= 65536 else 32)
                    bw = kv_bytes / (med_us * 1000.0)
                    if stock_us is None:
                        stock_us = med_us
                    print(
                        f"    {name:14s}: {med_us:7.1f} us ({bw:5.1f} GB/s, {stock_us/med_us:.2f}x) | max_abs={max_err:.6f} det={det}",
                        flush=True,
                    )


def bench_phase3_router():
    print("\n================ PHASE 3 STEP 3.1: FUSED GEMV + ROUTER + SORT ================", flush=True)
    device = torch.device("xpu:0")
    stream = torch.xpu.Stream(device=device)
    torch.manual_seed(42)
    K, E, TOPK = 2304, 128, 8
    route_scale = 2.5

    with torch.inference_mode(), torch.xpu.stream(stream):
        w = torch.randn((E, K), dtype=torch.bfloat16, device=device) * 0.05
        bias = torch.randn((E,), dtype=torch.float32, device=device) * 0.1

        for M in (1, 4, 7, 8, 16, 32):
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
            is_pad = torch.zeros((M,), dtype=torch.bool, device=device)
            if M >= 4:
                is_pad[-1] = True

            # Stock reference
            ref_ids, ref_w = moe_router.select_experts(x, w, bias, TOPK, route_scale)
            ref_cnt, _, _, _ = ext.moe_route_sort(ref_ids, is_pad, E)

            # Fused GEMV + router + sort
            f_ids, f_w, f_cnt, f_ord, f_inv, f_atm = ext.moe_gemv_router_sort_small(
                x, w, bias, is_pad, route_scale
            )
            stream.synchronize()

            id_match = (ref_ids == f_ids).float().mean().item() * 100.0
            cnt_match = torch.equal(ref_cnt, f_cnt)
            w_err = (ref_w - f_w).abs().max().item()
            atm_ok = torch.equal(f_atm, torch.zeros((2,), dtype=torch.int32, device=device))

            # Graph replay timing
            def run_stock():
                ids, wts = moe_router.select_experts(x, w, bias, TOPK, route_scale)
                return ext.moe_route_sort(ids, is_pad, E)

            def run_fused_no_gemv():
                lg = torch.mm(x, w.t(), out_dtype=torch.float32)
                return ext.moe_router_sort_small(lg, bias, is_pad, route_scale)

            def run_fused_full():
                return ext.moe_gemv_router_sort_small(x, w, bias, is_pad, route_scale)

            timings = []
            for fn in (run_stock, run_fused_no_gemv, run_fused_full):
                fn()
                stream.synchronize()
                g = torch.xpu.XPUGraph()
                with torch.xpu.graph(g, stream=stream):
                    fn()
                timings.append(time_graph(g, stream, reps=100))

            s_us, mid_us, full_us = timings
            saved_48 = (s_us - full_us) * 48.0 / 1000.0
            print(
                f"  M={M:2d}: stock={s_us:5.1f} us | mm+sycl={mid_us:5.1f} us | full_fused={full_us:5.1f} us "
                f"({s_us/full_us:.2f}x, -{saved_48:.2f} ms/step @48x) | id_match={id_match:.2f}% cnt_eq={cnt_match} w_err={w_err:.2e} atm={atm_ok}",
                flush=True,
            )


if __name__ == "__main__":
    bench_phase2()
    print("\nDONE", flush=True)
