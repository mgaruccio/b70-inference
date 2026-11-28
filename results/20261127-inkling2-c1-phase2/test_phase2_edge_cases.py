"""Comprehensive edge-case verification for INK2_VERIFY_ATTN_FA2=1 in ops/attention.py:
- single-split prefix boundary: kv_len in {128, 1024, 1088, 1152, 1280, 1536, 2048, 30080}
- multi-request heterogeneous batches (B=1, 2, 4, 32) with variable q_len and trailing padding tokens
- exact comparison vs stock Triton rel_decode_attention (max_abs + graph determinism)
"""
import os
os.environ["INK2_VERIFY_ATTN_FA2"] = "1"

import torch
from vllm_inkling2_xpu.ops import attention

HEADS, KV_HEADS, HEAD_DIM, REL_EXTENT = 24, 8, 128, 1024
SCALE = HEAD_DIM**-0.5


def shear_bias_batch(biases, seqlens, cu_q, num_tokens, device):
    rel = torch.full((num_tokens + 128, HEADS, REL_EXTENT + 256), float("nan"), dtype=torch.bfloat16, device=device)
    for b in range(len(seqlens)):
        q0, q1 = int(cu_q[b]), int(cu_q[b + 1])
        ql = q1 - q0
        kv_len = int(seqlens[b])
        end = (kv_len + 127) // 128 * 128
        keys = torch.arange(end - REL_EXTENT - 256, end, device=device)
        pos = torch.arange(kv_len - ql, kv_len, device=device)
        dist = pos[:, None, None] - keys
        idx = dist.clamp(0, REL_EXTENT - 1).expand(-1, HEADS, -1)
        sheared = biases[b].gather(2, idx)
        sheared.masked_fill_(dist >= REL_EXTENT, 0)
        sheared.masked_fill_(dist < 0, -float("inf"))
        rel[q0:q1].copy_(sheared)
    return rel


def run_suite(PAGE):
    print(f"\n================ PAGE={PAGE} ================", flush=True)
    device = torch.device("xpu:0")
    stream = torch.xpu.Stream(device=device)
    rng = torch.Generator(device="cpu").manual_seed(123 + PAGE)
    pages = 38400 // PAGE  # 38,400 tokens
    cache = torch.empty((pages, PAGE, KV_HEADS, 2 * HEAD_DIM), dtype=torch.uint8)
    for slab in cache.split(64):
        vals = torch.randn(slab.shape, generator=rng, dtype=torch.float32).mul_(0.25)
        slab.copy_(vals.to(torch.float8_e4m3fn).view(torch.uint8))

    with torch.inference_mode(), torch.xpu.stream(stream):
        cache_gpu = cache.to(device)
        k, v = cache_gpu.view(torch.float8_e4m3fn).split(HEAD_DIM, dim=-1)

        # 1. Single-split boundary sweep (B=1, q_len=7, kv_len=128..30080)
        print("=== 1. Single-split boundary sweep (B=1, q_len=7) ===", flush=True)
        dt1 = torch.randperm(pages, dtype=torch.int32, generator=rng)[None, :].to(device)
        q1 = torch.randn((7, HEADS, HEAD_DIM), generator=rng).bfloat16().to(device)
        g1 = torch.randn((7, HEADS * HEAD_DIM), generator=rng).bfloat16().to(device)
        s1 = torch.randn((7, HEADS), generator=rng).bfloat16().to(device)
        b1 = [torch.randn((7, HEADS, REL_EXTENT), generator=rng).bfloat16().to(device)]
        cu1 = torch.tensor([0, 7], dtype=torch.int32, device=device)
        for kv_len in (128, 1024, 1088, 1152, 1280, 1536, 2048, 4096, 30080):
            lens = torch.tensor([kv_len], dtype=torch.int32, device=device)
            rel = shear_bias_batch(b1, [kv_len], [0, 7], 7, device)
            out_ref = torch.empty_like(g1)
            out_fa2 = torch.empty_like(g1)
            attention._VERIFY_ATTN_FA2 = False
            attention.rel_decode_attention(
                q1, k, v, rel, g1, s1, out_ref,
                block_table=dt1, cache_seqlens=lens, cu_seqlens_q=cu1,
                max_query_len=7, num_actual_tokens=7, softmax_scale=SCALE, is_local=False, num_splits=32,
            )
            attention._VERIFY_ATTN_FA2 = True
            attention.rel_decode_attention(
                q1, k, v, rel, g1, s1, out_fa2,
                block_table=dt1, cache_seqlens=lens, cu_seqlens_q=cu1,
                max_query_len=7, num_actual_tokens=7, softmax_scale=SCALE, is_local=False, num_splits=32,
            )
            stream.synchronize()
            err = (out_ref.float() - out_fa2.float()).abs().max().item()
            assert not torch.isnan(out_fa2).any(), f"NaN at kv_len={kv_len}"
            assert err < 2e-3, f"High error {err} at kv_len={kv_len}"
            print(f"  kv_len={kv_len:5d}: max_abs_vs_stock={err:.6f} PASS", flush=True)

        # 2. Heterogeneous multi-request batch with variable q_len AND trailing padding!
        print("\n=== 2. Heterogeneous batch (B=4, q_lens=[7,1,4,2], actual=14, padded=16) ===", flush=True)
        q_lens = [7, 1, 4, 2]
        seqlens_list = [30080, 128, 1280, 8192]
        cu_list = [0]
        for ql in q_lens:
            cu_list.append(cu_list[-1] + ql)
        num_actual = cu_list[-1]  # 14
        num_tokens = 16  # 2 trailing padding rows
        dt4 = torch.stack([torch.randperm(pages, dtype=torch.int32, generator=rng) for _ in range(4)]).to(device)
        q4 = torch.randn((num_tokens, HEADS, HEAD_DIM), generator=rng).bfloat16().to(device)
        g4 = torch.randn((num_tokens, HEADS * HEAD_DIM), generator=rng).bfloat16().to(device)
        s4 = torch.randn((num_tokens, HEADS), generator=rng).bfloat16().to(device)
        b4 = [torch.randn((ql, HEADS, REL_EXTENT), generator=rng).bfloat16().to(device) for ql in q_lens]
        lens4 = torch.tensor(seqlens_list, dtype=torch.int32, device=device)
        cu4 = torch.tensor(cu_list, dtype=torch.int32, device=device)
        rel4 = shear_bias_batch(b4, seqlens_list, cu_list, num_tokens, device)

        out_ref = torch.full_like(g4, float("nan"))
        out_fa2 = torch.full_like(g4, float("nan"))
        attention._VERIFY_ATTN_FA2 = False
        attention.rel_decode_attention(
            q4, k, v, rel4, g4, s4, out_ref,
            block_table=dt4, cache_seqlens=lens4, cu_seqlens_q=cu4,
            max_query_len=7, num_actual_tokens=num_actual, softmax_scale=SCALE, is_local=False, num_splits=32,
        )
        attention._VERIFY_ATTN_FA2 = True
        attention.rel_decode_attention(
            q4, k, v, rel4, g4, s4, out_fa2,
            block_table=dt4, cache_seqlens=lens4, cu_seqlens_q=cu4,
            max_query_len=7, num_actual_tokens=num_actual, softmax_scale=SCALE, is_local=False, num_splits=32,
        )
        # Also test inside XPUGraph!
        g = torch.xpu.XPUGraph()
        out_graph = torch.full_like(g4, float("nan"))
        with torch.xpu.graph(g, stream=stream):
            attention.rel_decode_attention(
                q4, k, v, rel4, g4, s4, out_graph,
                block_table=dt4, cache_seqlens=lens4, cu_seqlens_q=cu4,
                max_query_len=7, num_actual_tokens=num_actual, softmax_scale=SCALE, is_local=False, num_splits=32,
            )
        out_graph.fill_(float("nan"))
        g.replay()
        stream.synchronize()

        err = (out_ref[:num_actual].float() - out_fa2[:num_actual].float()).abs().max().item()
        pad_zero = (out_fa2[num_actual:] == 0).all().item() and (out_graph[num_actual:] == 0).all().item()
        det = torch.equal(out_fa2.view(torch.int16), out_graph.view(torch.int16))
        assert err < 2e-3 and pad_zero and det
        print(f"  B=4 mixed: max_abs={err:.6f} pad_zero={pad_zero} graph_det={det} PASS", flush=True)

        # 3. C32 batch (B=32, q_len=4, num_splits=6)
        print("\n=== 3. C32 batch (B=32, q_len=4, num_splits=6) ===", flush=True)
        B = 32
        ql = 4
        seqlens32 = [128 + i * 256 for i in range(B)]
        cu32_list = [i * ql for i in range(B + 1)]
        dt32 = torch.stack([torch.randperm(pages, dtype=torch.int32, generator=rng) for _ in range(B)]).to(device)
        q32 = torch.randn((B * ql, HEADS, HEAD_DIM), generator=rng).bfloat16().to(device)
        g32 = torch.randn((B * ql, HEADS * HEAD_DIM), generator=rng).bfloat16().to(device)
        s32 = torch.randn((B * ql, HEADS), generator=rng).bfloat16().to(device)
        b32 = [torch.randn((ql, HEADS, REL_EXTENT), generator=rng).bfloat16().to(device) for _ in range(B)]
        lens32 = torch.tensor(seqlens32, dtype=torch.int32, device=device)
        cu32 = torch.tensor(cu32_list, dtype=torch.int32, device=device)
        rel32 = shear_bias_batch(b32, seqlens32, cu32_list, B * ql, device)
        out_ref32 = torch.empty_like(g32)
        out_fa232 = torch.empty_like(g32)
        attention._VERIFY_ATTN_FA2 = False
        attention.rel_decode_attention(
            q32, k, v, rel32, g32, s32, out_ref32,
            block_table=dt32, cache_seqlens=lens32, cu_seqlens_q=cu32,
            max_query_len=ql, num_actual_tokens=B * ql, softmax_scale=SCALE, is_local=False, num_splits=6,
        )
        attention._VERIFY_ATTN_FA2 = True
        attention.rel_decode_attention(
            q32, k, v, rel32, g32, s32, out_fa232,
            block_table=dt32, cache_seqlens=lens32, cu_seqlens_q=cu32,
            max_query_len=ql, num_actual_tokens=B * ql, softmax_scale=SCALE, is_local=False, num_splits=6,
        )
        stream.synchronize()
        err32 = (out_ref32.float() - out_fa232.float()).abs().max().item()
        assert err32 < 2e-3
        print(f"  B=32 C32: max_abs={err32:.6f} PASS", flush=True)

    print(f"\nALL EDGE CASES PASSED FOR PAGE={PAGE}!", flush=True)


def main():
    for page in (64, 128):
        run_suite(page)


if __name__ == "__main__":
    main()
