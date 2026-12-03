#!/usr/bin/env python3
"""Replay identical routed inputs through one real Inkling expert bank on XPU."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from hf_int4_g16_xpu import native_l0
from safetensors import safe_open
from vllm_inkling2_xpu.moe import Inkling2Experts, select_experts
from vllm_inkling2_xpu.moe_g16 import Inkling2G16Experts
from vllm_inkling2_xpu.ops import _inkling_nvfp4_xe2 as ext


def times(fn, reps):
    fn()
    fn()
    torch.xpu.synchronize()
    pairs = []
    for _ in range(reps):
        start = torch.xpu.Event(enable_timing=True)
        end = torch.xpu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        pairs.append((start, end))
    torch.xpu.synchronize()
    return [start.elapsed_time(end) for start, end in pairs]


def load(weights, overlay, layer):
    config = SimpleNamespace(**json.loads((weights / 'config.json').read_text())['text_config'])
    fmt = 'nvfp4' if layer < 20 else 'mxfp8'
    index = json.loads((weights / 'model.safetensors.index.json').read_text())['weight_map']
    prefix = f'model.llm.layers.{layer}.mlp.'

    def get(key):
        key = prefix + key
        with safe_open(weights / index[key], framework='pt', device='cpu') as f:
            return f.get_tensor(key).to('xpu')

    with torch.device('xpu'):
        stock = Inkling2Experts(config, fmt)
        g16 = Inkling2G16Experts(config, fmt, layer, overlay / f'layer-{layer:02d}.safetensors')
    for k, p in stock.named_parameters():
        p.copy_(get('experts.' + k))
    stock.process_weights_after_loading()
    g16.load_overlay()
    return config, stock, g16, get('gate.weight'), get('gate.bias')


def measure(config, stock, g16, x, gate, bias, reps, xmx=None):
    rms = x.float().square().mean(dim=-1, keepdim=True).rsqrt()
    x = (x.float() * rms).to(torch.bfloat16)
    router = lambda: select_experts(x, gate, bias, config.num_experts_per_tok, config.route_scale)
    ids, weights = router()
    routing = (ids, weights, None)
    got = g16(x, routing)
    expected = stock(x, routing)
    assert got.shape == expected.shape == x.shape
    assert torch.isfinite(got).all().item() and torch.isfinite(expected).all().item()
    flat = ids.to(torch.int32).flatten().contiguous()
    counts = torch.bincount(flat.long(), minlength=config.n_routed_experts).cpu()
    result = {'m': len(x), 'active_experts': int((counts > 0).sum()), 'max_rows_expert': int(counts.max()),
              'route_ms': times(router, reps), 'stock_ms': times(lambda: stock(x, routing), reps),
              'g16_ms': times(lambda: g16(x, routing), reps)}
    if xmx is not None:
        candidate = xmx(x, routing)
        delta = candidate.float() - got.float()
        rel_rms = (delta.square().mean().sqrt() / got.float().square().mean().sqrt().clamp_min(1e-9)).item()
        result.update(xmx_ms=times(lambda: xmx(x, routing), reps),
                      xmx_rel_rms=rel_rms, xmx_max_abs=delta.abs().max().item())
        if not torch.isfinite(candidate).all().item() or rel_rms > 0.02:
            raise RuntimeError(f'XMX expert numerical check failed at M={len(x)}: {result}')
    if len(x) >= g16._kernels.GROUPED_MIN_TOKENS:
        stages = {k: [] for k in ('bucket_ms', 'gate_rotate_ms', 'gate_gemm_ms', 'swiglu_ms', 'down_rotate_ms', 'down_gemm_ms')}
        topk = config.num_experts_per_tok
        for block, flat_block in zip(x.split(g16._kernels.DEFAULT_CHUNK_TOKENS),
                                     flat.split(g16._kernels.DEFAULT_CHUNK_TOKENS * topk), strict=True):
            w13, w2 = g16.w13.packed(), g16.w2.packed()
            bucket = lambda: native_l0.moe_bucket_native(flat_block, config.n_routed_experts)
            buckets = bucket()
            rot1 = lambda: native_l0.moe_rotate_native(block, w13.signs)
            r1 = rot1()
            tile1 = lambda: native_l0.moe_tile_native(r1, w13.q_pack, w13.u_pack, w13.d_row, None, buckets,
                                                      config.num_experts_per_tok, False)
            h = tile1()
            act_fn = ext.fused_swiglu_interleaved_vec if len(h) >= 1024 else ext.fused_swiglu_interleaved
            swiglu = lambda: act_fn(h, config.mlp_gate_softcap, config.mlp_up_softcap)
            y = swiglu()
            rot2 = lambda: native_l0.moe_rotate_native(y, w2.signs)
            r2 = rot2()
            tile2 = lambda: native_l0.moe_tile_native(r2, w2.q_pack, w2.u_pack, w2.d_row, None, buckets, 1, False)
            for values, fn in zip(stages.values(), (bucket, rot1, tile1, swiglu, rot2, tile2), strict=True):
                values.append(times(fn, reps))
        result.update({k: [sum(t) for t in zip(*v, strict=True)] for k, v in stages.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('overlay', type=Path)
    parser.add_argument('--layer', type=int, default=6)
    parser.add_argument('--trials', type=int, default=9)
    parser.add_argument('--xmx-min-tokens', type=int, default=0)
    a = parser.parse_args()
    if a.xmx_min_tokens < 0:
        parser.error('--xmx-min-tokens must be nonnegative')
    torch.manual_seed(616)
    os.environ.pop('INK2_G16_XMX_MIN_TOKENS', None)
    with torch.inference_mode():
        config, stock, g16, gate, bias = load(a.weights, a.overlay, a.layer)
        xmx = None
        if a.xmx_min_tokens:
            os.environ['INK2_G16_XMX_MIN_TOKENS'] = str(a.xmx_min_tokens)
            fmt = 'nvfp4' if a.layer < 20 else 'mxfp8'
            with torch.device('xpu'):
                xmx = Inkling2G16Experts(config, fmt, a.layer, a.overlay / f'layer-{a.layer:02d}.safetensors')
            xmx.load_overlay()
        for m in (1, 8, 16, 64, 512, 1024, 2048):
            x = torch.randn(m, config.hidden_size, dtype=torch.bfloat16, device='cpu').to('xpu')
            print(json.dumps({'layer': a.layer, **measure(config, stock, g16, x, gate, bias, a.trials, xmx)}), flush=True)


if __name__ == '__main__':
    main()
