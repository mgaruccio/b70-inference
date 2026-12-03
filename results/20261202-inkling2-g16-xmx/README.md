# Inkling 2 Mini all-24 HF-INT4-G16: grouped Xe2/XMX prefill

**Tier:** development, performance and numerical correctness, not a model-quality evaluation. **Primary control:** existing all-24 G16 runtime (`795eec8`, pinned HF-INT4-G16 `6dbc774`); **candidate:** identical checkpoint, G16 overlay and software except large-batch MoE dispatch/GEMM. Also measure native stock NVFP4/MXFP8 as a performance reference. Reuse all 24 G16 banks; the 12-layer core is still visited three times. The dense stack, router, SwiGLU, tokenizer, and public API remain unchanged. Goal: recover as much of the stock prefill and c8 serving throughput as possible while keeping the existing G16 small-batch decode path and resident memory savings. Stock parity is the target, not an assumed result.

## External evidence shaping the experiment

- [Pinned HF-INT4-G16 technical report](https://raw.githubusercontent.com/SergiioB/vllm-hf-int4-g16-xpu/6dbc774196582d4dae76540675351be4d8d65940/docs/TECHNICAL-REPORT.md): dense W4A8 DPAS prefill and routed W4A16 serve paths are different. The current routed `HF_MOE_TILE_BODY` uses vector FP32 FMAs, not the dense DPAS kernel. Upstream HEAD still points to this revision.
- [Intel Triton architecture](https://github.com/intel/intel-xpu-backend-for-triton/blob/main/docs/ARCHITECTURE.md): `tt.dot` with MMA operand layouts is the portable lowering path to DPAS. Validate generated code and performance on Xe2, not just that a dot compiles.
- [PyTorch XPU Event](https://docs.pytorch.org/docs/stable/generated/torch.xpu.Event.html) and [vLLM bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/): use queued XPU event elapsed time for kernel work and an end-to-end OpenAI streaming client for served metrics. Keep startup/JIT separate.

## Test process before implementation

1. Use a scratch plugin on the B70 (275 W, installed torch/vLLM XPU), real official model and existing verified all-24 overlays; don't touch the production launcher or install into the serving venv. Request an exclusive GPU window and restart/health-check the unchanged systemd service on exit. No quality suite for this stage.
2. Replay the same seeded activations/routes through both kernels with real core-layer packed tensors, including skew/padding, at M=1, 8, 16, 64, 512, 1024 and 2048 (the server's chunk limit). Compare outputs to FP32 reconstructed G16 math where practical, and check finite results, reference tolerance, invalid routes, and changed-routing graph replay. Warm each arm, then retain stage/total XPU event samples. A profiler if needed should distinguish routing/rotation from GEMM time; no unverified performance claim from source or an isolated benchmark.
3. Verify the real looped model via the loopback OpenAI API using the existing `run-b70.sh` runner, stock/all24-native/all24-XMX/all24-native with `SKIP_QUALITY=1 QUICK_CONTEXT=1`. Verify every remapped expert bank, exercise full decode graphs, and require a 16-token `/v1/completions` response with finite logprobs plus successful 512/128 synthetic serving at c1/2/4/8 and cold 512/8192/16384 probes. Keep raw per-trial metrics and engine logs; compare TTFT, TPOT, tok/s, no failed requests/preemptions, and loaded weights/KV capacity. Check production `/health` and unchanged launcher after the run. Do not promote.

## Baseline replay: slowdown is in the grouped GEMMs

`replay_moe.py` loads the shipped and G16 expert tensors for layers 6 and 20 and uses real router weight/bias on identical seeded, RMS-normalized synthetic activations. This isolates expert execution, not the full model; no trace from a real prompt was collected. Warmed medians in ms, across nine queued XPU-event timings (see [raw replay](replay.log)):

| Layer / tokens | Stock expert forward | Vector G16 expert forward | G16 gate-up + down GEMMs | G16 bucket + both rotations |
|---|---:|---:|---:|---:|
| core 6 / 1 | 0.137 | 0.112 | — | — |
| core 6 / 64 | 0.984 | 1.518 | 1.465 | 0.108 |
| core 6 / 512 | 1.702 | 7.948 | 7.697 | 0.137 |
| core 6 / 2048 | 5.156 | 30.794 | 29.764 | 0.497 |
| tail 20 / 2048 | 5.849 | 30.814 | 29.776 | 0.500 |

Stage medians are independent and need not add exactly to the forward median. At 2048 tokens the two expert GEMMs accounted for about 97% of the G16 forward time on both banks; optimizing routing alone could not close this gap. Preserve the small-batch native G16 path and prototype an XMX grouped path. The service passed `/health` after replay.

## Grouped XMX prototype: layer replay

Runtime candidate `b29e217` uses BF16 DPAS after the FP32 Hadamard rotation, applies row scales in FP32, and reads the same resident G16 packed tensors. There is no second resident expert copy. Offline Intel Triton output for both projection shapes contained DPAS. The B70 passed all 25 focused tests, including changed-routing XPU graph replay. Real packed-layer output differences vs vector G16 were at most 0.54% relative RMS on these inputs (not a model-quality claim).

| Bank / tokens | Stock ms | Original G16 ms | Grouped XMX G16 ms |
|---|---:|---:|---:|
| core 6 / 64 | 0.988 | 1.519 | 2.589 |
| core 6 / 512 | 1.700 | 7.957 | 4.435 |
| core 6 / 2048 | 5.153 | 30.792 | 14.832 |
| tail 20 / 2048 | 5.860 | 30.801 | 14.701 |

[Raw XMX replay and tests](xmx-replay.log). Large expert forwards were 1.8–2.1× faster than vector G16, but small batches were slower when forced onto XMX. The serving arm uses `BENCH_XMX_MIN_TOKENS=512` to keep the original path for decode and to avoid the known loss at 64 tokens. Actual serving order is all24 → all24-xmx → all24 → stock, to bracket the primary comparison with all24 vector controls.

## All-24 serving result on one B70

[Raw run](run-20261202-235410.Sq8Ica/) · [runtime patch](inkling-xpu-xmx.patch) (apply on `795eec8`, or on the base plus [the original G16 patch](../20261202-inkling2-g16/inkling-xpu-g16.patch)). On `b70-dev`, after staging the patched plugin and reusing the packed overlay, run:

```sh
INKLING_BENCH_PLUGIN="$base/plugin-xmx" BENCH_XMX_MIN_TOKENS=512 \
  SKIP_QUALITY=1 QUICK_CONTEXT=1 bash "$base/run-b70.sh" all24 all24-xmx all24 stock
```

Same pinned model and 275 W B70; Torch 2.15 XPU, Triton 3.9 XPU, vLLM 0.34 XPU environment; FP8 KV, 32,768 configured context, full decode graphs, no prefix caching or speculative decoding. `all24-xmx` verified all 24 native bank loads and the XMX threshold on every bank. All four smoke requests returned 16 tokens; all 48 serving trials completed without failed requests or preemptions. Throughput values are medians of the three trials per candidate/stock arm and the six combined vector-control trials.
The scratch server's Triton cache contains [new `_grouped_gemm` compilations during the XMX arm](serving-triton-cache.txt), separately from the replay cache. The candidate smoke text was the same as in the other three arms. No inference-quality claim is made.

| C (512 in / 128 out) | Vector G16 tok/s | XMX G16 tok/s | Stock tok/s | XMX vs vector | XMX vs stock |
|---:|---:|---:|---:|---:|---:|
| 1 | 49.67 | 53.66 | 51.89 | +8.0% | +3.4% |
| 2 | 74.69 | 83.21 | 89.51 | +11.4% | −7.0% |
| 4 | 100.23 | 118.00 | 142.52 | +17.7% | −17.2% |
| 8 | 121.67 | 148.64 | 213.64 | +22.2% | −30.4% |

| Cold prompt tokens | Vector G16 TTFT | XMX G16 TTFT | Stock TTFT | XMX vs vector |
|---:|---:|---:|---:|---:|
| 512 | 0.428 s | 0.248 s | 0.136 s | −42.2% |
| 8,192 | 6.729 s | 3.628 s | 1.940 s | −46.1% |
| 16,384 | 13.547 s | 7.343 s | 3.969 s | −45.8% |

Cold decode stayed within 0.3% of vector G16 (at 16K: **54.90 tok/s**, stock **51.01 tok/s**). Static loading memory stayed at **15.47 GiB**, versus stock **17.88 GiB**. Reported KV capacity was **588,029** tokens versus stock **444,444**; this is allocator capacity, not a tested context limit. Longest measured prompt was 16,384. [Production restoration](run-20261202-235410.Sq8Ica/restoration.txt) passed; no variant was promoted.

This is a verified improvement to all-24 G16, not stock parity. Next target: profile the grouped XMX tile and tune tiling and packed-load/unpack overhead with identical routes, especially at medium batch sizes where the existing vector path is still selected and stock pulls ahead. No model-quality suite was run.
