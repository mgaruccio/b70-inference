"""Isolate CUTLASS Xe2 `varlen_fwd` prefix latency vs split-tail latency across Q_LEN in {5, 7, 8}
and KV lengths {30080, 65536, 131072, 375000} on Arc Pro B70.
"""
from statistics import median
from time import perf_counter_ns

import torch
import vllm_xpu_kernels._vllm_fa2_C  # noqa: F401
from vllm.triton_utils import tl, triton
from vllm_inkling2_xpu.ops import attention, attention_triton

HEADS, KV_HEADS, HEAD_DIM, PAGE, REL_EXTENT = 24, 8, 128, 64, 1024
SCALE = HEAD_DIM**-0.5
LENGTHS = (30_080, 65_536, 131_072, 375_000)
SEED = 71


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _rel_tail_split_kernel(
    Q, K, V, Rel, BlockTable, SeqLens, PrefixLens, CuSeqlensQ,
    OPart, LsePart,
    softmax_scale, num_tokens, num_splits,
    stride_q_t, stride_q_h, stride_kv_blk, stride_kv_slot, stride_kv_h,
    stride_rel_t, stride_bt,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
    PAGE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Split-KV relative-bias tail `[k_prefix, seqlen_k)` writing slots `split in [0, num_splits)`."""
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
    OPart, LsePart, PrefixOut, PrefixLse, PrefixLens, CuSeqlensQ,
    Gate, Sink, Y,
    num_tokens, num_reqs,
    stride_gate, stride_sink,
    H: tl.constexpr, KV_H: tl.constexpr, G: tl.constexpr, Q_LEN_MAX: tl.constexpr,
    D: tl.constexpr, TAIL_SPLITS: tl.constexpr, BLOCK_S: tl.constexpr,
):
    """Merge TAIL_SPLITS FP32 partials + 1 FA2 prefix (BF16 out + nat-log LSE) + gate & sink."""
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_d = tl.arange(0, D)

    # For C1/uniform batches: req = row // Q_LEN_MAX, tok = row % Q_LEN_MAX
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


def time_graph(g, stream, reps=16):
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


def run_qlen(q_len: int):
    print(f"\n================ Q_LEN={q_len} (GQA={q_len*3}) ================", flush=True)
    ref_rows = tuple((t, h) for t in (0, q_len // 2, q_len - 1) for h in (0, 2, 3, 12, 23))
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    pages = (max(LENGTHS) + PAGE - 1) // PAGE
    block_table = torch.randperm(pages, dtype=torch.int32, generator=rng)[None, :]
    q = torch.randn(q_len, HEADS, HEAD_DIM, generator=rng).bfloat16()
    bias = torch.randn(q_len, HEADS, REL_EXTENT, generator=rng).bfloat16()
    gate = torch.randn(q_len, HEADS * HEAD_DIM, generator=rng).bfloat16()
    sinks = torch.randn(q_len, HEADS, generator=rng).bfloat16()
    cache = _make_cache(pages, rng)

    device = torch.device("xpu:0")
    stream = torch.xpu.Stream(device=device)
    tokens_ref, heads_ref = zip(*ref_rows)
    TAIL_SPLITS = 16

    with torch.inference_mode(), torch.xpu.stream(stream):
        cache_gpu = cache.to(device)
        k, v = cache_gpu.view(torch.float8_e4m3fn).split(HEAD_DIM, dim=-1)
        dq, dg, ds, dt = (t.to(device) for t in (q, gate, sinks, block_table))
        rel = dq.new_full((q_len + 128, HEADS, REL_EXTENT + 256), float("nan"))
        out = torch.empty_like(dg)
        lens = torch.tensor([LENGTHS[0]], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
        cu_q_1 = torch.tensor([0, 1], dtype=torch.int32, device=device)
        cu_k_dummy = torch.tensor([0, 0], dtype=torch.int32, device=device)
        ones_scale = torch.ones((1,), dtype=torch.float32, device=device)
        prefix_lens = torch.empty((1,), dtype=torch.int32, device=device)
        fa2_out = torch.empty((1, KV_HEADS * q_len * 3, HEAD_DIM), dtype=torch.bfloat16, device=device)
        o_part = torch.empty((TAIL_SPLITS, q_len, HEADS, HEAD_DIM), dtype=torch.float32, device=device)
        lse_part = torch.empty((TAIL_SPLITS, q_len, HEADS), dtype=torch.float32, device=device)
        lse_pre_holder = [None]

        def run_fa2_only(num_splits):
            torch.sub(lens, q_len + REL_EXTENT - 1, out=prefix_lens)
            prefix_lens.clamp_(min=0)
            prefix_lens.floor_divide_(PAGE).mul_(PAGE)
            q_flat = dq.view(q_len, KV_HEADS, 3, HEAD_DIM).transpose(0, 1).reshape(1, KV_HEADS * q_len * 3, HEAD_DIM).contiguous()
            _, lse_pre = torch.ops._vllm_fa2_C.varlen_fwd(
                q_flat, k, v, fa2_out, cu_q_1, cu_k_dummy, prefix_lens, None, dt, None,
                1, 409000, 0.0, None, ones_scale, ones_scale, SCALE, None,
                False, False, -1, -1, 0.0, True, None, num_splits, False, None, None,
            )
            lse_pre_holder[0] = lse_pre

        def run_tail_only():
            _rel_tail_split_kernel[(KV_HEADS * TAIL_SPLITS, 1)](
                dq, k, v, rel, dt, lens, prefix_lens, cu_q, o_part, lse_part,
                SCALE, q_len, TAIL_SPLITS,
                dq.stride(0), dq.stride(1), k.stride(0), k.stride(1), k.stride(2),
                rel.stride(0), dt.stride(0),
                H=HEADS, G=3, D=HEAD_DIM, E=REL_EXTENT, PAGE=PAGE, BLOCK_M=32, BLOCK_N=64,
                num_warps=4, num_stages=2,
            )
            _combine_prefix_and_tail_kernel[(q_len, HEADS)](
                o_part, lse_part, fa2_out, lse_pre_holder[0], prefix_lens, cu_q, dg, ds, out,
                q_len, 1, dg.stride(0), ds.stride(0),
                H=HEADS, KV_H=KV_HEADS, G=3, Q_LEN_MAX=q_len, D=HEAD_DIM,
                TAIL_SPLITS=TAIL_SPLITS, BLOCK_S=16, num_warps=4,
            )

        def run_full(num_splits):
            run_fa2_only(num_splits)
            run_tail_only()

        def run_stock():
            attention.rel_decode_attention(
                dq, k, v, rel, dg, ds, out,
                block_table=dt, cache_seqlens=lens, cu_seqlens_q=cu_q,
                max_query_len=q_len, num_actual_tokens=q_len,
                softmax_scale=SCALE, is_local=False, num_splits=32,
            )

        rel[:q_len].copy_(_shear_bias(bias, LENGTHS[0], q_len))
        # Warmup & capture
        arms = [
            ("stock_s32", run_stock),
            ("fa2_only_s32", lambda: run_fa2_only(32)),
            ("tail_only_s16", run_tail_only),
            ("full_s32", lambda: run_full(32)),
            ("full_s64", lambda: run_full(64)),
        ]
        graphs = {}
        for name, fn in arms:
            fn()
            stream.synchronize()
            g = torch.xpu.XPUGraph()
            with torch.xpu.graph(g, stream=stream):
                fn()
            graphs[name] = (g, fn)

        for kv_len in LENGTHS:
            lens.fill_(kv_len)
            rel[:q_len].copy_(_shear_bias(bias, kv_len, q_len))
            ref = _fp64_reference(q, cache, block_table, bias, gate, sinks, kv_len, q_len, ref_rows)
            kv_bytes = kv_len * KV_HEADS * HEAD_DIM * 2
            print(f"\n  kv_len={kv_len} ({kv_bytes/1e6:.1f} MB, 560 GB/s floor={kv_bytes/560000:.1f} us):", flush=True)
            stock_us = None
            for name, (g, fn) in graphs.items():
                if name.startswith("stock") or name.startswith("full"):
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
                med_us = time_graph(g, stream)
                bw = kv_bytes / (med_us * 1000.0)
                if stock_us is None:
                    stock_us = med_us
                print(
                    f"    {name:14s}: {med_us:7.1f} us ({bw:5.1f} GB/s, {stock_us/med_us:.2f}x) | max_abs={max_err:.6f} det={det}",
                    flush=True,
                )


if __name__ == "__main__":
    for ql in (5, 7, 8):
        run_qlen(ql)
    print("\nDONE", flush=True)
