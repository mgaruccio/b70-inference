"""Phase 2 Step 2.1 prototype & sweep: Triton 2D-block-load split-KV verify attention
with split bias-free prefix loop vs stock `_rel_attention_kernel`.

Uses the exact FP64 oracle and synchronized XPUGraph replay methodology from
`results/20261127-inkling2-verify-splits/bench_verify_attention_splits.py`
across 30,080 / 65,536 / 131,072 / 375,000 FP8 KV tokens on Arc Pro B70.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from vllm.triton_utils import tl, triton
from vllm_inkling2_xpu.ops import attention, attention_prefill

Q_LEN, HEADS, KV_HEADS, HEAD_DIM, PAGE, REL_EXTENT = 8, 24, 8, 128, 64, 1024
SCALE = HEAD_DIM**-0.5
LENGTHS = (30_080, 65_536, 131_072, 375_000)
SEED = 71
BANDWIDTH_GB_S = 560.0
REF_ROWS = tuple((t, h) for t in (0, 4, 7) for h in (0, 2, 3, 12, 23))
_SHEAR_TILE = tl.constexpr(128)


@triton.jit
def _rel_verify_2d_kernel(
    Q,
    KV,
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    softmax_scale,
    num_tokens,
    num_kv_rows,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_rel_t,
    stride_bt,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    KV_W: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    HEAD_ROWS: tl.constexpr,
    HEAD_COLS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Full-attention split-KV verify kernel using Xe2 2D block loads on FP8 KV.

    Splits visible keys into:
      1. Bias-free prefix `[0, n_prefix * BLOCK_N)`: zero causal/bias/mask checks.
      2. Relative-bias tail `[n_prefix * BLOCK_N, n_hi * BLOCK_N)`: exact bias + causal mask.
    Writes MODE_PARTIAL (Out [S, T, H, D], Lse [S, T, H] in log2) for existing combine.
    """
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634

    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1

    # Keys strictly older than E from the earliest query in this tile are bias-free and visible
    # for every valid query row in the tile.
    k_prefix_end = tl.maximum(pos_lo - E + 1, 0)
    n_prefix = tl.minimum(k_prefix_end, seqlen_k) // BLOCK_N
    n_hi = (tl.minimum(pos_hi + 1, seqlen_k) + BLOCK_N - 1) // BLOCK_N

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    kvd = tl.make_tensor_descriptor(KV, [num_kv_rows, KV_W], [KV_W, 1], [BLOCK_N, D])
    bt = BlockTable + req.to(tl.int64) * stride_bt
    col = kv_head * HEAD_COLS

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    # 1. Bias-free prefix loop: pure 2D block loads + DPAS, no masking or bias loads!
    prefix_iters = tl.maximum(n_prefix - split + num_splits - 1, 0) // num_splits
    for i in range(prefix_iters):
        n = split + i * num_splits
        k0 = n * BLOCK_N
        page = tl.load(bt + k0 // PAGE)
        row = page * ROWS_PER_BLOCK + kv_head * HEAD_ROWS + k0 % PAGE
        k = kvd.load([row, col]).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = kvd.load([row, col + D]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        m_i = m_new

    # 2. Relative-bias + causal tail loop (<= ~17 pages total across all splits)
    tail_iters = tl.maximum(n_hi - n_prefix - split + num_splits - 1, 0) // num_splits
    for i in range(tail_iters):
        n = n_prefix + split + i * num_splits
        k0 = n * BLOCK_N
        keys = k0 + tl.arange(0, BLOCK_N)
        key_valid = keys < seqlen_k
        page = tl.load(bt + k0 // PAGE)
        row = page * ROWS_PER_BLOCK + kv_head * HEAD_ROWS + k0 % PAGE
        k = kvd.load([row, col]).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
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
        v = kvd.load([row, col + D]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    part = (split * num_tokens + token) * H + head
    tl.store(Lse + part, lse2, mask=row_valid)
    tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


def launch_verify_2d(
    q, k, v, rel, gate, sinks, out, block_table, cache_seqlens, cu_seqlens_q,
    *, num_splits, block_n, num_warps, num_stages, grf_mode=None,
):
    num_tokens, heads, head_dim = q.shape
    blocks, page, kv_heads, _ = k.shape
    group = heads // kv_heads
    rows_per_block, head_rows, head_cols, kv_w = attention_prefill._kv_layout(k, v)
    kv_base = k.view(torch.uint8).untyped_storage()
    # View the full backing KV tensor as [blocks * rows_per_block, kv_w] fp8
    kv_flat = torch.empty(0, dtype=k.dtype, device=k.device).set_(
        kv_base, k.storage_offset(), (blocks * rows_per_block, kv_w)
    )
    o_part = torch.empty((num_splits, num_tokens, heads, head_dim), dtype=torch.float32, device=q.device)
    lse_part = torch.empty((num_splits, num_tokens, heads), dtype=torch.float32, device=q.device)
    block_m = 32  # 8 * 3 = 24 <= 32
    tokens_per_tile = block_m // group
    grid = (triton.cdiv(Q_LEN, tokens_per_tile), kv_heads * num_splits, 1)
    kwargs = dict(num_warps=num_warps, num_stages=num_stages)
    if grf_mode is not None:
        kwargs["grf_mode"] = grf_mode
    _rel_verify_2d_kernel[grid](
        q, kv_flat, rel, block_table, cache_seqlens, cu_seqlens_q, o_part, lse_part,
        SCALE, num_tokens, blocks * rows_per_block, num_splits,
        q.stride(0), q.stride(1), rel.stride(0), block_table.stride(0),
        H=heads, G=group, D=head_dim, E=REL_EXTENT, PAGE=page, KV_W=kv_w,
        ROWS_PER_BLOCK=rows_per_block, HEAD_ROWS=head_rows, HEAD_COLS=head_cols,
        BLOCK_M=block_m, BLOCK_N=block_n, **kwargs,
    )
    attention._rel_decode_combine_kernel[
        (num_tokens, heads, 1)
    ](
        o_part, lse_part, gate, sinks, out,
        num_tokens, num_tokens, gate.stride(0), sinks.stride(0),
        H=heads, D=head_dim, NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits), BLOCK_D=head_dim, GATED=True,
        num_warps=4,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()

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

    configs = [
        ("stock_s32", None),
        ("2d_bn16_s32_w4_st2",     dict(num_splits=32, block_n=16, num_warps=4, num_stages=2, grf_mode=None)),
        ("2d_bn32_s32_w4_st2",     dict(num_splits=32, block_n=32, num_warps=4, num_stages=2, grf_mode=None)),
        ("2d_bn64_s32_w4_st2",     dict(num_splits=32, block_n=64, num_warps=4, num_stages=2, grf_mode=None)),
        ("2d_bn32_s32_w4_st3",     dict(num_splits=32, block_n=32, num_warps=4, num_stages=3, grf_mode=None)),
        ("2d_bn32_s32_w8_st2",     dict(num_splits=32, block_n=32, num_warps=8, num_stages=2, grf_mode=None)),
        ("2d_bn64_s32_w8_st2",     dict(num_splits=32, block_n=64, num_warps=8, num_stages=2, grf_mode=None)),
        ("2d_bn32_s64_w4_st2",     dict(num_splits=64, block_n=32, num_warps=4, num_stages=2, grf_mode=None)),
        ("2d_bn64_s64_w4_st2",     dict(num_splits=64, block_n=64, num_warps=4, num_stages=2, grf_mode=None)),
        ("2d_bn32_s16_w4_st2",     dict(num_splits=16, block_n=32, num_warps=4, num_stages=2, grf_mode=None)),
        ("2d_bn32_s32_w4_st2_256", dict(num_splits=32, block_n=32, num_warps=4, num_stages=2, grf_mode="large")),
        ("2d_bn64_s32_w4_st2_256", dict(num_splits=32, block_n=64, num_warps=4, num_stages=2, grf_mode="large")),
    ]

    results = []
    with torch.inference_mode(), torch.xpu.stream(stream):
        k, v = cache.to(device).view(torch.float8_e4m3fn).split(HEAD_DIM, dim=-1)
        dq, dg, ds, dt = (t.to(device) for t in (q, gate, sinks, block_table))
        rel = dq.new_full((Q_LEN + 128, HEADS, REL_EXTENT + 256), float("nan"))
        out = torch.empty_like(dg)
        lens = torch.tensor([LENGTHS[0]], dtype=torch.int32, device=device)
        cu_q = torch.tensor([0, Q_LEN], dtype=torch.int32, device=device)

        def make_fn(cfg):
            if cfg is None:
                return lambda: attention.rel_decode_attention(
                    dq, k, v, rel, dg, ds, out,
                    block_table=dt, cache_seqlens=lens, cu_seqlens_q=cu_q,
                    max_query_len=Q_LEN, num_actual_tokens=Q_LEN,
                    softmax_scale=SCALE, is_local=False, num_splits=32,
                )
            return lambda: launch_verify_2d(
                dq, k, v, rel, dg, ds, out, dt, lens, cu_q, **cfg
            )

        # Capture XPUGraph per config
        graphs = {}
        rel[:Q_LEN].copy_(_shear_bias(bias, LENGTHS[0]))
        for name, cfg in configs:
            fn = make_fn(cfg)
            try:
                fn()
                stream.synchronize()
                g = torch.xpu.XPUGraph()
                with torch.xpu.graph(g, stream=stream):
                    fn()
                graphs[name] = (g, fn)
            except Exception as exc:
                print(f"SKIP {name}: {exc}", flush=True)

        tokens_ref, heads_ref = zip(*REF_ROWS)
        for kv_len in LENGTHS:
            lens.fill_(kv_len)
            rel[:Q_LEN].copy_(_shear_bias(bias, kv_len))
            ref = _fp64_reference(q, cache, block_table, bias, gate, sinks, kv_len)
            kv_bytes = kv_len * KV_HEADS * HEAD_DIM * 2
            print(f"\n=== kv_len={kv_len} (compulsory {kv_bytes/1e6:.1f} MB, 560 GB/s floor={kv_bytes/(BANDWIDTH_GB_S*1e3):.1f} us) ===", flush=True)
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
                for _ in range(6):
                    t0 = perf_counter_ns()
                    for _ in range(16):
                        g.replay()
                    stream.synchronize()
                    times.append((perf_counter_ns() - t0) / (1000.0 * 16))
                med_us = median(times)
                bw = kv_bytes / (med_us * 1000.0)
                if stock_us is None:
                    stock_us = med_us
                speedup = stock_us / med_us
                row = dict(
                    kv_len=kv_len, name=name, median_us=round(med_us, 1),
                    bw_gbps=round(bw, 1), speedup=round(speedup, 2),
                    max_abs=round(max_err, 5), mean_abs=round(mean_err, 6), det=det,
                )
                results.append(row)
                print(
                    f"  {name:24s}: {med_us:7.1f} us ({bw:5.1f} GB/s, {speedup:.2f}x) | "
                    f"max_abs={max_err:.5f} mean_abs={mean_err:.6f} det={det}",
                    flush=True,
                )

    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
