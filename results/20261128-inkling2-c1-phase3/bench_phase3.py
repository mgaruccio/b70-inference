"""Microbenchmark Phase 3 Steps 3.2 (sconv block_t=8 + multi-Q attn_res) and 3.3 (loop blend)
on Intel Arc Pro B70 using XPUGraph replay timing and exactness verification.
"""
from statistics import median
from time import perf_counter_ns

import torch
from vllm.triton_utils import tl, tldevice, triton
from vllm_inkling2_xpu.ops import attn_res as attn_res_mod
from vllm_inkling2_xpu.ops import conv_mix as conv_mix_mod
from vllm_inkling2_xpu.ops import loop as loop_mod
from vllm_inkling2_xpu.ops import sconv as sconv_mod
from vllm_inkling2_xpu.ops.norm import rsqrt


@triton.jit
def _conv_mix_row_q1_kernel(
    x_ptr, cache_ptr, weight_ptr, conv_out_ptr, res_ptr, addend_ptr,
    pos_ptr, seq_idx_ptr, slot_ptr, block_table_ptr, qstart_ptr,
    stack_ptr, last_ptr, query_ptr, norm_w_ptr, out_ptr,
    stride_x, stride_c_blk, stride_c_h, stride_c_n,
    stride_w0, stride_w1, stride_bt, stride_s,
    max_blocks, N, scale, eps, norm_eps,
    D: tl.constexpr, W: tl.constexpr, OFF: tl.constexpr, WS: tl.constexpr, H: tl.constexpr,
    N_STACK: tl.constexpr, HAS_RES: tl.constexpr, HAS_ADDEND: tl.constexpr,
    HAS_LAST: tl.constexpr, APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr,
):
    """Fused short_conv + Q=1 attn_res for small T<=32: 1 WG per token, scalar tap control."""
    t = tl.program_id(0).to(tl.int64)
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D

    slot = tl.load(slot_ptr + t)
    valid = slot >= 0
    pos = tl.load(pos_ptr + t)
    req = tl.load(seq_idx_ptr + t).to(tl.int64)
    qstart = tl.load(qstart_ptr + t)

    ca_col = tl.minimum(da // WS, H - 1) * stride_c_h + OFF + da % WS
    cb_col = tl.minimum(db // WS, H - 1) * stride_c_h + OFF + db % WS
    cache_dtype = cache_ptr.dtype.element_ty

    # Preload cached taps first (same order as CACHE_FIRST in _sconv_kernel)
    # Since t is scalar, we can directly pick x vs cache per tap with zero divergence!
    cur_a = tl.load(x_ptr + t * stride_x + da, ma, other=0.0).to(cache_dtype)
    cur_b = tl.load(x_ptr + t * stride_x + db, mb, other=0.0).to(cache_dtype)

    acc_a = tl.zeros((BLOCK_A,), tl.float32)
    acc_b = tl.zeros((BLOCK_B,), tl.float32)
    for k in tl.static_range(W):
        lag = W - 1 - k
        src = pos - lag
        row = t - lag
        wa = tl.load(weight_ptr + da * stride_w0 + k * stride_w1, ma, other=0.0).to(cache_dtype).to(tl.float32)
        wb = tl.load(weight_ptr + db * stride_w0 + k * stride_w1, mb, other=0.0).to(cache_dtype).to(tl.float32)
        if valid and (src >= 0):
            if row >= qstart:
                xa = tl.load(x_ptr + row * stride_x + da, ma, other=0.0).to(cache_dtype).to(tl.float32)
                xb = tl.load(x_ptr + row * stride_x + db, mb, other=0.0).to(cache_dtype).to(tl.float32)
            else:
                lblk = tl.minimum(src // N, max_blocks - 1)
                blk = tl.load(block_table_ptr + req * stride_bt + lblk).to(tl.int64)
                cbase = cache_ptr + blk * stride_c_blk + (src % N) * stride_c_n
                xa = tl.load(cbase + ca_col, ma, other=0.0).to(tl.float32)
                xb = tl.load(cbase + cb_col, mb, other=0.0).to(tl.float32)
            acc_a = tl.fma(xa, wa, acc_a)
            acc_b = tl.fma(xb, wb, acc_b)

    if valid:
        dst_base = cache_ptr + (slot // N).to(tl.int64) * stride_c_blk + (slot % N) * stride_c_n
        tl.store(dst_base + ca_col, cur_a, ma)
        tl.store(dst_base + cb_col, cur_b, mb)

    out_dtype = conv_out_ptr.dtype.element_ty
    ya = ((acc_a + cur_a.to(tl.float32)) * scale).to(out_dtype)
    yb = ((acc_b + cur_b.to(tl.float32)) * scale).to(out_dtype)
    row_off = t * D
    if HAS_ADDEND:
        aa = tl.load(addend_ptr + row_off + da, ma, other=0.0).to(tl.float32)
        ab = tl.load(addend_ptr + row_off + db, mb, other=0.0).to(tl.float32)
        if HAS_RES:
            aa = tl.load(res_ptr + row_off + da, ma, other=0.0).to(tl.float32) + aa
            ab = tl.load(res_ptr + row_off + db, mb, other=0.0).to(tl.float32) + ab
        ya = (aa + ya.to(tl.float32)).to(out_dtype)
        yb = (ab + yb.to(tl.float32)).to(out_dtype)
    tl.store(conv_out_ptr + row_off + da, ya, ma)
    tl.store(conv_out_ptr + row_off + db, yb, mb)

    # Now fused attn_res (Q=1, NORMALIZE=True) with conv_out already in registers!
    la = ya.to(tl.float32)
    lb = yb.to(tl.float32)
    if HAS_LAST:
        la = tl.load(last_ptr + row_off + da, ma, other=0.0).to(tl.float32) + la
        lb = tl.load(last_ptr + row_off + db, mb, other=0.0).to(tl.float32) + lb

    qa = tl.load(query_ptr + da, ma, other=0.0)
    qb = tl.load(query_ptr + db, mb, other=0.0)
    n_idx = tl.arange(0, BLOCK_N)
    logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK):
        sa = tl.load(stack_ptr + n * stride_s + row_off + da, ma, other=0.0).to(tl.float32)
        sb = tl.load(stack_ptr + n * stride_s + row_off + db, mb, other=0.0).to(tl.float32)
        rstd = rsqrt(tl.fma(tl.sum(sa * sa) + tl.sum(sb * sb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        logits = tl.where(n_idx == n, (tl.sum(qa * sa) + tl.sum(qb * sb)) * rstd, logits)
    rstd_l = rsqrt(tl.fma(tl.sum(la * la) + tl.sum(lb * lb), 1.0 / D, eps))
    inv_rms = tl.where(n_idx == N_STACK, rstd_l, inv_rms)
    logits = tl.where(n_idx == N_STACK, (tl.sum(qa * la) + tl.sum(qb * lb)) * rstd_l, logits)

    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    probs = probs * inv_rms

    mix_a = tl.zeros((BLOCK_A,), tl.float32)
    mix_b = tl.zeros((BLOCK_B,), tl.float32)
    for n in tl.static_range(N_STACK):
        p = tl.sum(tl.where(n_idx == n, probs, 0.0))
        sa = tl.load(stack_ptr + n * stride_s + row_off + da, ma, other=0.0).to(tl.float32)
        sb = tl.load(stack_ptr + n * stride_s + row_off + db, mb, other=0.0).to(tl.float32)
        mix_a = tl.fma(p, sa, mix_a)
        mix_b = tl.fma(p, sb, mix_b)
    p_l = tl.sum(tl.where(n_idx == N_STACK, probs, 0.0))
    mix_a = tl.fma(p_l, la, mix_a) * inv_sum
    mix_b = tl.fma(p_l, lb, mix_b) * inv_sum

    if APPLY_NORM:
        out_rstd = rsqrt(tl.div_rn(tl.sum(mix_a * mix_a) + tl.sum(mix_b * mix_b), D) + norm_eps)
        nwa = tl.load(norm_w_ptr + da, ma, other=0.0).to(tl.float32)
        nwb = tl.load(norm_w_ptr + db, mb, other=0.0).to(tl.float32)
        mix_a = mix_a * out_rstd * nwa
        mix_b = mix_b * out_rstd * nwb
    tl.store(out_ptr + row_off + da, mix_a.to(out_ptr.dtype.element_ty), ma)
    tl.store(out_ptr + row_off + db, mix_b.to(out_ptr.dtype.element_ty), mb)


def time_graph(fn, stream, reps=100):
    fn()
    stream.synchronize()
    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g, stream=stream):
        fn()
    for _ in range(5):
        g.replay()
    stream.synchronize()
    times = []
    for _ in range(9):
        t0 = perf_counter_ns()
        for _ in range(reps):
            g.replay()
        stream.synchronize()
        times.append((perf_counter_ns() - t0) / (1000.0 * reps))
    return median(times)


# ---------------- Step 3.2b: Multi-Q AttnRes (1 WG per token across Q=3 or Q=4) ----------------
@triton.jit
def _attn_res_multiq_tiled_kernel(
    Stack, Last, Addend, Queries, NormW, Out,
    stride_s, T, eps, norm_eps,
    D: tl.constexpr, N_STACK: tl.constexpr, NUM_Q: tl.constexpr,
    HAS_ADDEND: tl.constexpr, NORMALIZE: tl.constexpr, APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """One program per token processes all Q queries simultaneously, reading Stack once per pass."""
    t = tl.program_id(0).to(tl.int64)
    row_off = t * D
    n_idx = tl.arange(0, BLOCK_N)
    d_idx = tl.arange(0, BLOCK_D)
    q_idx = tl.arange(0, NUM_Q)

    # Pass 1: per-source inverse RMS (computed ONCE!) and all Q query dot products.
    logits = tl.full((NUM_Q, BLOCK_N), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        sum_sq = tl.zeros((BLOCK_D,), tl.float32)
        dots = tl.zeros((NUM_Q, BLOCK_D), tl.float32)
        for d0 in tl.range(0, D, BLOCK_D):
            offs = d0 + d_idx
            mask = offs < D
            if n < N_STACK:
                x = tl.load(Stack + n * stride_s + row_off + offs, mask, other=0).to(tl.float32)
            else:
                x = tl.load(Last + row_off + offs, mask, other=0).to(tl.float32)
                if HAS_ADDEND:
                    x = x + tl.load(Addend + row_off + offs, mask, other=0).to(tl.float32)
            sum_sq = tl.fma(x, x, sum_sq)
            q_mat = tl.load(Queries + q_idx[:, None] * D + offs[None, :], mask=mask[None, :], other=0.0)
            dots = tl.fma(q_mat, x[None, :], dots)
        rstd = rsqrt(tl.fma(tl.sum(sum_sq), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        dot_sum = tl.sum(dots, axis=1) * rstd  # [NUM_Q]
        logits = tl.where((n_idx == n)[None, :], dot_sum[:, None], logits)

    probs = tldevice.exp(logits - tl.max(logits, axis=1)[:, None])
    inv_sum = tl.div_rn(1.0, tl.sum(probs, axis=1))[:, None]  # [NUM_Q, 1]
    if NORMALIZE:
        probs = probs * inv_rms[None, :]
    weights = probs * inv_sum  # [NUM_Q, BLOCK_N]

    if not APPLY_NORM:
        for d0 in tl.range(0, D, BLOCK_D):
            offs = d0 + d_idx
            mask = offs < D
            acc = tl.zeros((NUM_Q, BLOCK_D), tl.float32)
            for n in tl.static_range(N_STACK + 1):
                if n < N_STACK:
                    x = tl.load(Stack + n * stride_s + row_off + offs, mask, other=0).to(tl.float32)
                else:
                    x = tl.load(Last + row_off + offs, mask, other=0).to(tl.float32)
                    if HAS_ADDEND:
                        x = x + tl.load(Addend + row_off + offs, mask, other=0).to(tl.float32)
                w_n = tl.sum(tl.where((n_idx == n)[None, :], weights, 0.0), axis=1)  # [NUM_Q]
                acc = tl.fma(w_n[:, None], x[None, :], acc)
            tl.store(
                Out + q_idx[:, None].to(tl.int64) * T * D + row_off + offs[None, :],
                acc.to(Out.dtype.element_ty),
                mask=mask[None, :],
            )
    else:
        out_sum_sq = tl.zeros((NUM_Q,), tl.float32)
        for d0 in tl.range(0, D, BLOCK_D):
            offs = d0 + d_idx
            mask = offs < D
            acc = tl.zeros((NUM_Q, BLOCK_D), tl.float32)
            for n in tl.static_range(N_STACK + 1):
                if n < N_STACK:
                    x = tl.load(Stack + n * stride_s + row_off + offs, mask, other=0).to(tl.float32)
                else:
                    x = tl.load(Last + row_off + offs, mask, other=0).to(tl.float32)
                    if HAS_ADDEND:
                        x = x + tl.load(Addend + row_off + offs, mask, other=0).to(tl.float32)
                w_n = tl.sum(tl.where((n_idx == n)[None, :], weights, 0.0), axis=1)
                acc = tl.fma(w_n[:, None], x[None, :], acc)
            out_sum_sq += tl.sum(acc * acc, axis=1)
        out_rstd = rsqrt(tl.div_rn(out_sum_sq, D) + norm_eps)  # [NUM_Q]
        for d0 in tl.range(0, D, BLOCK_D):
            offs = d0 + d_idx
            mask = offs < D
            acc = tl.zeros((NUM_Q, BLOCK_D), tl.float32)
            for n in tl.static_range(N_STACK + 1):
                if n < N_STACK:
                    x = tl.load(Stack + n * stride_s + row_off + offs, mask, other=0).to(tl.float32)
                else:
                    x = tl.load(Last + row_off + offs, mask, other=0).to(tl.float32)
                    if HAS_ADDEND:
                        x = x + tl.load(Addend + row_off + offs, mask, other=0).to(tl.float32)
                w_n = tl.sum(tl.where((n_idx == n)[None, :], weights, 0.0), axis=1)
                acc = tl.fma(w_n[:, None], x[None, :], acc)
            w_norm = tl.load(NormW + q_idx[:, None] * D + offs[None, :], mask=mask[None, :], other=0.0).to(tl.float32)
            acc = acc * out_rstd[:, None] * w_norm
            tl.store(
                Out + q_idx[:, None].to(tl.int64) * T * D + row_off + offs[None, :],
                acc.to(Out.dtype.element_ty),
                mask=mask[None, :],
            )


# ---------------- Step 3.3: Split-2048+256 Pair RMSNorm & Blend RMSNorm + Fused Up-BMM ----------------
@triton.jit
def _pair_rms_norm_split_kernel(
    Dest, Message, Out, stride_dest_s, T, eps,
    D: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + (s * T + t) * D
    dest_a = tl.load(d_base + da, ma, other=0.0)
    dest_b = tl.load(d_base + db, mb, other=0.0)
    msg_a = tl.load(m_base + da, ma, other=0.0)
    msg_b = tl.load(m_base + db, mb, other=0.0)
    dest_rstd = rsqrt(tl.div_rn(tl.sum(dest_a * dest_a) + tl.sum(dest_b * dest_b), D) + eps)
    msg_rstd = rsqrt(tl.div_rn(tl.sum(msg_a * msg_a) + tl.sum(msg_b * msg_b), D) + eps)
    out = Out + (s * T + t) * (2 * D)
    tl.store(out + da, (dest_a * dest_rstd).to(Out.dtype.element_ty), ma)
    tl.store(out + db, (dest_b * dest_rstd).to(Out.dtype.element_ty), mb)
    tl.store(out + D + da, (msg_a * msg_rstd).to(Out.dtype.element_ty), ma)
    tl.store(out + D + db, (msg_b * msg_rstd).to(Out.dtype.element_ty), mb)


@triton.jit
def _blend_rms_norm_split_kernel(
    Dest, Message, GainForget, NormW, Out,
    stride_dest_s, stride_w_s, T, norm_eps,
    D: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    row = s * T + t
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    ma = da < D
    mb = db < D
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + row * D
    gf_base = GainForget + row * (2 * D)
    dest_a = tl.load(d_base + da, ma, other=0.0)
    dest_b = tl.load(d_base + db, mb, other=0.0)
    msg_a = tl.load(m_base + da, ma, other=0.0)
    msg_b = tl.load(m_base + db, mb, other=0.0)
    ga = tldevice.tanh(tl.load(gf_base + da, ma, other=0.0))
    gb = tldevice.tanh(tl.load(gf_base + db, mb, other=0.0))
    fa = tldevice.tanh(tl.load(gf_base + D + da, ma, other=0.0))
    fb = tldevice.tanh(tl.load(gf_base + D + db, mb, other=0.0))
    xa = (1.0 - fa) * dest_a + ga * msg_a
    xb = (1.0 - fb) * dest_b + gb * msg_b
    rstd = rsqrt(tl.div_rn(tl.sum(xa * xa) + tl.sum(xb * xb), D) + norm_eps)
    wa = tl.load(NormW + s * stride_w_s + da, ma, other=0.0).to(tl.float32)
    wb = tl.load(NormW + s * stride_w_s + db, mb, other=0.0).to(tl.float32)
    tl.store(Out + row * D + da, (xa * rstd * wa).to(Out.dtype.element_ty), ma)
    tl.store(Out + row * D + db, (xb * rstd * wb).to(Out.dtype.element_ty), mb)


@triton.jit
def _fused_up_blend_rms_norm_kernel(
    Dest, Message, Hidden, Wgf, NormW, Out,
    stride_dest_s, stride_w_s, T, norm_eps,
    D: tl.constexpr, R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Fuses `gain_forget = bmm(hidden, Wgf^T)` + `(1-tanh(f))*dest + tanh(g)*msg` + RMSNorm."""
    s = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    row = s * T + t
    r_idx = tl.arange(0, R)
    d_idx = tl.arange(0, BLOCK_D)
    h = tl.load(Hidden + row * R + r_idx).to(tl.float32)  # [R]
    w_base = Wgf + s * (2 * D) * R
    d_base = Dest + s * stride_dest_s + t * D
    m_base = Message + row * D

    # Pass 1: compute sum_sq of blended x across tiles
    sum_sq = 0.0
    for d0 in tl.range(0, D, BLOCK_D):
        offs = d0 + d_idx
        mask = offs < D
        wg = tl.load(w_base + offs[:, None] * R + r_idx[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        wf = tl.load(w_base + (D + offs)[:, None] * R + r_idx[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        g = tldevice.tanh(tl.sum(wg * h[None, :], axis=1))
        f = tldevice.tanh(tl.sum(wf * h[None, :], axis=1))
        dest = tl.load(d_base + offs, mask, other=0.0)
        msg = tl.load(m_base + offs, mask, other=0.0)
        x = (1.0 - f) * dest + g * msg
        sum_sq += tl.sum(x * x)
    rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)

    # Pass 2: store normalized output (Wgf stays hot in L1/L2)
    for d0 in tl.range(0, D, BLOCK_D):
        offs = d0 + d_idx
        mask = offs < D
        wg = tl.load(w_base + offs[:, None] * R + r_idx[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        wf = tl.load(w_base + (D + offs)[:, None] * R + r_idx[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
        g = tldevice.tanh(tl.sum(wg * h[None, :], axis=1))
        f = tldevice.tanh(tl.sum(wf * h[None, :], axis=1))
        dest = tl.load(d_base + offs, mask, other=0.0)
        msg = tl.load(m_base + offs, mask, other=0.0)
        x = (1.0 - f) * dest + g * msg
        wn = tl.load(NormW + s * stride_w_s + offs, mask, other=0.0).to(tl.float32)
        tl.store(Out + row * D + offs, (x * rstd * wn).to(Out.dtype.element_ty), mask)


def main():
    device = torch.device("xpu:0")
    stream = torch.xpu.Stream(device=device)
    torch.manual_seed(7)
    D = 2304
    T = 7

    with torch.inference_mode(), torch.xpu.stream(stream):
        # 1. Step 3.2a: short_conv block_t=8 vs block_t=1 (called 96x/step!)
        print("=== Step 3.2a: short_conv (T=7, C=2304, W=4) [~96x/step] ===", flush=True)
        x = torch.randn((T, D), dtype=torch.bfloat16, device=device)
        w = torch.randn((D, 4), dtype=torch.bfloat16, device=device)
        cache = torch.randn((8, 1, 64, D), dtype=torch.bfloat16, device=device)
        addend = torch.randn((T, D), dtype=torch.bfloat16, device=device)
        res = torch.randn((T, D), dtype=torch.bfloat16, device=device)
        pos = torch.arange(100, 100 + T, dtype=torch.int32, device=device)
        bt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
        seq_idx = torch.zeros((T,), dtype=torch.int32, device=device)
        slots = torch.arange(100, 100 + T, dtype=torch.int32, device=device)
        qstart = torch.zeros((T,), dtype=torch.int32, device=device)
        out_ref = torch.empty_like(x)
        out_cand = torch.empty_like(x)

        def run_sconv(bt_val, bc_val, nw, dst):
            grid = (triton.cdiv(T, bt_val), triton.cdiv(D, bc_val))
            sconv_mod._sconv_kernel[grid](
                x, cache, w, dst, res, addend, pos, seq_idx, slots, bt, qstart,
                T, x.stride(0), cache.stride(0), cache.stride(1), cache.stride(2),
                w.stride(0), w.stride(1), bt.stride(0), bt.shape[1], cache.shape[2],
                5.0**-0.5, W=4, OFF=0, WS=D, H=1, HAS_RES=True, HAS_ADDEND=True,
                BT=bt_val, BLOCK_C=bc_val, SKIP_IDLE_CACHE=False, num_warps=nw, enable_fp_fusion=False,
            )

        run_sconv(1, 1024, 4, out_ref)
        stock_sc = time_graph(lambda: run_sconv(1, 1024, 4, out_ref), stream)
        print(f"  stock (BT=1, BC=1024, nw=4): {stock_sc:5.1f} us", flush=True)
        for bt_v, bc_v, nw in [(8, 256, 4), (8, 512, 4), (8, 256, 8), (8, 512, 8)]:
            run_sconv(bt_v, bc_v, nw, out_cand)
            stream.synchronize()
            eq = torch.equal(out_ref, out_cand)
            us = time_graph(lambda: run_sconv(bt_v, bc_v, nw, out_cand), stream)
            print(f"  cand  (BT={bt_v}, BC={bc_v:4d}, nw={nw}): {us:5.1f} us ({stock_sc/us:.2f}x, {(stock_sc-us)*96/1000:.2f} ms @96x) exact={eq}", flush=True)

        # 1b. Step 3.2c: Fused conv_mix (short_conv + Q=1 attn_res in 1 kernel!) [88x/step]
        print("\n=== Step 3.2c: Fused conv_mix Q=1 (T=7, D=2304, N_STACK=3) [~88x/step] ===", flush=True)
        cache8 = torch.randn((8, 8, 64, 288), dtype=torch.bfloat16, device=device)
        stack3 = torch.randn((3, T, D), dtype=torch.bfloat16, device=device)
        last_t = torch.randn((T, D), dtype=torch.bfloat16, device=device)
        q1 = torch.randn((1, D), dtype=torch.float32, device=device) * (D**-0.5)
        nw1 = torch.randn((1, D), dtype=torch.bfloat16, device=device)
        cout_ref = torch.empty_like(x)
        cout_f = torch.empty_like(x)
        out_f = torch.empty((1, T, D), dtype=torch.bfloat16, device=device)

        def run_cm_stock():
            return conv_mix_mod.conv_mix(
                x, w, cache8, pos, bt, seq_idx, slots, qstart, 0, 288,
                cout_ref, res, addend, stack3, last_t, q1, nw1, 1e-6, 1e-6,
            )

        def run_cm_fused(nw=8):
            _conv_mix_row_q1_kernel[(T,)](
                x, cache8, w, cout_f, res, addend,
                pos, seq_idx, slots, bt, qstart,
                stack3, last_t, q1, nw1, out_f,
                x.stride(0), cache8.stride(0), cache8.stride(1), cache8.stride(2),
                w.stride(0), w.stride(1), bt.stride(0), stack3.stride(0),
                bt.shape[1], cache8.shape[2], 5.0**-0.5, 1e-6, 1e-6,
                D=D, W=4, OFF=0, WS=288, H=8, N_STACK=3,
                HAS_RES=True, HAS_ADDEND=True, HAS_LAST=True, APPLY_NORM=True,
                BLOCK_N=4, BLOCK_A=2048, BLOCK_B=256, num_warps=nw, enable_fp_fusion=False,
            )
            return out_f

        ref_cm = run_cm_stock()
        f_cm = run_cm_fused(8)
        stream.synchronize()
        us_cm_st = time_graph(run_cm_stock, stream)
        us_cm_f8 = time_graph(lambda: run_cm_fused(8), stream)
        us_cm_f4 = time_graph(lambda: run_cm_fused(4), stream)
        eq_co = torch.equal(cout_ref, cout_f)
        err_cm = (ref_cm.float() - f_cm.float()).abs().max().item()
        print(
            f"  stock={us_cm_st:5.1f} us | fused_nw8={us_cm_f8:5.1f} us ({us_cm_st/us_cm_f8:.2f}x, {(us_cm_st-us_cm_f8)*88/1000:.2f} ms @88x) | "
            f"fused_nw4={us_cm_f4:5.1f} us ({us_cm_st/us_cm_f4:.2f}x, {(us_cm_st-us_cm_f4)*88/1000:.2f} ms @88x) | conv_eq={eq_co} max_err={err_cm:.2e}",
            flush=True,
        )

        # 2. Step 3.2b: Verify ops/conv_mix.py fused Q=1, Q=3, N_STACK=0, norm=None, padding slots!
        print("\n=== Step 3.2b: ops/conv_mix.py fused edge cases & Q=3 timing ===", flush=True)
        stack4 = torch.randn((4, T, D), dtype=torch.bfloat16, device=device)
        q3 = torch.randn((3, D), dtype=torch.float32, device=device) * (D**-0.5)
        nw3 = torch.randn((3, D), dtype=torch.bfloat16, device=device)
        cout_st = torch.empty_like(x)
        cout_fu = torch.empty_like(x)
        for label, st_t, lst_t, q_t, nw_t, res_t, add_t, sl_t in [
            ("Q=3 N_STACK=4 norm=True", stack4, None, q3, nw3, res, addend, slots),
            ("Q=1 N_STACK=0 norm=True", stack4[:0], None, q1, nw1, None, None, slots),
            ("Q=1 N_STACK=3 norm=None", stack3, last_t, q1, None, None, None, slots),
            ("Q=1 pad slot=-1", stack3, last_t, q1, nw1, res, addend, torch.tensor([100, 101, 102, 103, 104, -1, -1], dtype=torch.int32, device=device)),
        ]:
            conv_mix_mod._FUSED_CONV_MIX = False
            r_st = conv_mix_mod.conv_mix(x, w, cache8, pos, bt, seq_idx, sl_t, qstart, 0, 288, cout_st, res_t, add_t, st_t, lst_t, q_t, nw_t, 1e-6, 1e-6)
            conv_mix_mod._FUSED_CONV_MIX = True
            r_fu = conv_mix_mod.conv_mix(x, w, cache8, pos, bt, seq_idx, sl_t, qstart, 0, 288, cout_fu, res_t, add_t, st_t, lst_t, q_t, nw_t, 1e-6, 1e-6)
            stream.synchronize()
            err = (r_st.float() - r_fu.float()).abs().max().item()
            ceq = torch.equal(cout_st, cout_fu)
            assert ceq and err < 1e-3, f"FAIL {label}: ceq={ceq} err={err}"
            if label.startswith("Q=3"):
                conv_mix_mod._FUSED_CONV_MIX = False
                us_st = time_graph(lambda: conv_mix_mod.conv_mix(x, w, cache8, pos, bt, seq_idx, sl_t, qstart, 0, 288, cout_st, res_t, add_t, st_t, lst_t, q_t, nw_t, 1e-6, 1e-6), stream)
                conv_mix_mod._FUSED_CONV_MIX = True
                us_fu = time_graph(lambda: conv_mix_mod.conv_mix(x, w, cache8, pos, bt, seq_idx, sl_t, qstart, 0, 288, cout_fu, res_t, add_t, st_t, lst_t, q_t, nw_t, 1e-6, 1e-6), stream)
                print(f"  {label}: stock={us_st:5.1f} us -> fused={us_fu:5.1f} us ({us_st/us_fu:.2f}x) ceq={ceq} max_err={err:.2e} PASS", flush=True)
            else:
                print(f"  {label}: ceq={ceq} max_err={err:.2e} PASS", flush=True)

        # 3. Step 3.3: Loop blend (S=3 attn [~24x/step] + S=1 mlp [~24x/step], R=64 or 128)
        print("\n=== Step 3.3: Loop controller blend (T=7, D=2304) ===", flush=True)
        for S, R, calls in [(3, 64, 24), (1, 64, 24), (3, 128, 24)]:
            dest = torch.randn((S, T, D), dtype=torch.float32, device=device)
            msg = torch.randn((S, T, D), dtype=torch.float32, device=device)
            w_down = torch.randn((S, R, 2 * D), dtype=torch.bfloat16, device=device) * 0.02
            w_gf = torch.randn((S, 2 * D, R), dtype=torch.bfloat16, device=device) * 0.02
            norm_w = torch.randn((S, D), dtype=torch.bfloat16, device=device)

            def run_stock_blend():
                pair = loop_mod.pair_rms_norm(dest, msg)
                h = torch.bmm(pair, w_down.transpose(1, 2))
                gf = torch.bmm(h, w_gf.transpose(1, 2), out_dtype=torch.float32)
                return loop_mod.blend_rms_norm(dest, msg, gf, norm_w, 1e-6)

            def run_split_blend():
                pair = msg.new_empty((S, T, 2 * D), dtype=torch.bfloat16)
                _pair_rms_norm_split_kernel[(S, T)](
                    dest, msg, pair, dest.stride(0), T, 1e-6, D=D, BLOCK_A=2048, BLOCK_B=256, num_warps=8
                )
                h = torch.bmm(pair, w_down.transpose(1, 2))
                gf = torch.bmm(h, w_gf.transpose(1, 2), out_dtype=torch.float32)
                out = msg.new_empty((S, T, D), dtype=torch.bfloat16)
                _blend_rms_norm_split_kernel[(S, T)](
                    dest, msg, gf, norm_w, out, dest.stride(0), norm_w.stride(0), T, 1e-6,
                    D=D, BLOCK_A=2048, BLOCK_B=256, num_warps=8, enable_fp_fusion=False,
                )
                return out

            def run_fused_up_blend(bd=64, nw=4):
                pair = msg.new_empty((S, T, 2 * D), dtype=torch.bfloat16)
                _pair_rms_norm_split_kernel[(S, T)](
                    dest, msg, pair, dest.stride(0), T, 1e-6, D=D, BLOCK_A=2048, BLOCK_B=256, num_warps=8
                )
                h = torch.bmm(pair, w_down.transpose(1, 2))
                out = msg.new_empty((S, T, D), dtype=torch.bfloat16)
                _fused_up_blend_rms_norm_kernel[(S, T)](
                    dest, msg, h, w_gf, norm_w, out, dest.stride(0), norm_w.stride(0), T, 1e-6,
                    D=D, R=R, BLOCK_D=bd, num_warps=nw, enable_fp_fusion=False,
                )
                return out

            ref_b = run_stock_blend()
            sp_b = run_split_blend()
            fu_b = run_fused_up_blend(64, 4)
            stream.synchronize()
            us_st = time_graph(run_stock_blend, stream)
            us_sp = time_graph(run_split_blend, stream)
            us_fu64 = time_graph(lambda: run_fused_up_blend(64, 4), stream)
            us_fu128 = time_graph(lambda: run_fused_up_blend(128, 4), stream)
            print(
                f"  S={S} R={R:3d}: stock={us_st:5.1f} us | split2048+256={us_sp:5.1f} us (err={(ref_b-sp_b).abs().max():.2e}) | "
                f"fused_up64={us_fu64:5.1f} us ({us_st/us_fu64:.2f}x, {(us_st-us_fu64)*calls/1000:.2f} ms @{calls}x, err={(ref_b-fu_b).abs().max():.2e}) | "
                f"fused_up128={us_fu128:5.1f} us",
                flush=True,
            )

    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
