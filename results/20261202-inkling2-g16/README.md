# Inkling 2 Mini: HF-INT4-G16 on Arc Pro B70

**Tier:** quality-sensitive development run. **Baseline:** the official `thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7` mixed NVFP4/MXFP8, served with the same Inkling XPU runtime and flags as the candidates. First replace only the four MXFP8 expert banks (layers 20–23); then replace all 24 banks. Dense weights, router behavior, gate/up softcaps and tokenizer stay unchanged. Stage 2 transcodes already-quantized NVFP4 weights; it is not a BF16-master quantization. Start with round-to-nearest and no BiasCorr, no speculator for attribution, same power cap, KV dtype, context, prefix policy and sampling for every arm.

## External references and preflight

- [SergiioB HF-INT4-G16, pinned `6dbc774`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/tree/6dbc774196582d4dae76540675351be4d8d65940): BF16 source converter, Had128 packing and native/Triton W4A16 kernels. Both Inkling expert widths fit Had128. The metadata-only dry run rejects the shipped `model.llm.layers.0.mlp.experts.w13_weight` / `w2_weight` and scale tensors; the stock Inkling runtime also does not dispatch HF-INT4-G16 experts.
- [Thinking Machines model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini): only the mixed NVFP4/MXFP8 release is documented. The [unofficial BF16 reconstruction](https://huggingface.co/agentmessier/Inkling-2-Mini-bf16) explicitly dequantizes the public weights. There is already a [request for BF16 in discussion #4](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/4).
  [Posted a follow-up requesting the original checkpoint or original routed experts](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/4#6b106f7fa07c3672515d3d1d).
- [vLLM bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/): measure at the serving boundary, retaining machine-readable requests, throughput, TTFT and time per output token.
- [Runtime patch](inkling-xpu-g16.patch) against `mgaruccio/vllm-inkling2-xpu@cd76259cde41a4b90f37f16490c90d23f88ebf94` and the [offline packer](../../scripts/quantize_inkling2_g16.py) reproduce the experimental overlay; no model weight files are included.

## End-to-end test process

1. Use the real pinned official weights and one Intel Arc Pro B70 on `b70-dev`. Prepare a scratch checkout and native build separately from the production environment. Only pause production for GPU work; restore the existing systemd unit afterward even on failure. Do not change its launcher or promote a variant.
2. Pack only layers 20–23 first. Launch stock and candidate sequentially on a loopback-only scratch port with the same runtime, and confirm `/health` and real greedy `/v1/completions` responses. Require the candidate log to identify all intended loaded expert banks, the expected output token count and finite logprobs. Compare the same fixed prompts and logprobs from both arms. An unmodified device, correct layer mapping and stable generation must pass before measuring.
3. Run interleaved serving measurements using `vllm bench serve --dataset-name random --random-input-len 512 --random-output-len 128 --seed 616 --max-concurrency N` for `N=1,2,4,8` (same model alias and separate port; warm up before measurement), plus cold context probes with caching disabled. Save exact commands, raw JSON, runtime/GPU state, warmup and any failures. No production traffic runs during the measurement.
4. Measure quality via real fixed-prompt greedy output identity/first divergence, held-out prompt logprob delta on the same token positions and a fixed GSM8K subset with exact final-answer scoring. Treat token divergence as diagnostic, not accuracy. Run the same tests for all-24 when the smaller arm is proven; keep per-arm raw results and label any sweep/suite not run. Restart production and verify the original endpoint.

## Observed preflight

- Independently compiled the pinned upstream native extension on `b70-dev` with `icpx`, Torch `2.15.0+xpu` and Level Zero. See [native build log](native-build.log). This did not exercise the G16 kernel.
- `SMOKE_ONLY=1 bash run-b70.sh stock` (with `INKLING_BENCH_PLUGIN` set to the existing Track 1 plugin) served the official checkpoint on the scratch port on the 275 W B70. The greedy smoke request returned all 16 requested token IDs and logprobs. Production was restarted afterward and returned HTTP 200 at `/health`; launcher checksum was unchanged. See [launch](stock-preflight/launch.txt), [raw response](stock-preflight/smoke.json) and [restore check](stock-preflight/restoration.txt). No candidate benchmark yet.
- The [offline packer](../../scripts/quantize_inkling2_g16.py) passed five focused CPU tests and validated packing real checkpoint slices (one expert per layer) from both source formats. The full four-bank conversion was started on CPU so it does not require a production outage.
- Experimental Inkling runtime: `920b5db` plus `807488c` on `pi/inkling-g16-runtime`, staged manually in `b70-dev` scratch over the production plugin files (no change to production). The packed sidecar keeps gate rows followed by up rows; the runtime interleaves the packed output columns once at load time for Inkling's stock fused SwiGLU. The runtime adapter's original test run passed 18 CPU tests (two XPU tests skipped); actual serving remains the integration test.
- Full four-bank pack succeeded: `2,175,270,912` bytes of packed expert tensors in `987.14 s` using CPU, with production still online. See [pack log](pack-mx4.log).
- Native four-bank serving smoke passed after fixing scratch entry-point discovery and moving the bank-load message under vLLM's logger (`795eec8`). The engine logged exactly `[20, 21, 22, 23]` on the native backend, and `/v1/completions` returned all 16 requested tokens and logprobs with the expected answer. See [engine log](mx4-preflight/server.log), [raw response](mx4-preflight/smoke.json), and [production restore check](mx4-preflight/restoration.txt).

## Four-layer results: MXFP8 → G16 (development tier)

[Raw stock → mx4 → stock run](run-20261202-195452.bFHy4D/). Replay with `QUICK_CONTEXT=1 bash run-b70.sh stock mx4 stock` after staging the pinned weights, runtime and overlay. One B70 at 275 W; FP8 KV, 32,768 configured context, decode graphs, no speculative decoding or prefix caching. Latency and throughput below are medians of the three trial-level metrics for G16 and the six trial-level metrics from the two stock arms. All 36 `vllm bench serve` trials completed without failed requests; no preemptions.

| Concurrency (512 in / 128 out) | Stock out tok/s | mx4 out tok/s | Change | Stock → mx4 median TTFT | Stock → mx4 median TPOT |
|---:|---:|---:|---:|---:|---:|
| 1 | 52.03 | 52.26 | +0.44% | 137.5 → 163.2 ms | 18.29 → 18.00 ms |
| 2 | 89.12 | 89.17 | +0.06% | 207.2 → 240.7 ms | 20.74 → 20.88 ms |
| 4 | 142.04 | 140.84 | −0.84% | 518.5 → 474.3 ms | 24.88 → 24.82 ms |
| 8 | 213.75 | 205.25 | −3.98% | 648.9 → 780.9 ms | 32.25 → 32.91 ms |

Cold C1 spot checks had the clearest latency tradeoff: +1.50–1.66% decode tok/s but +18.89–20.44% TTFT across 512, 8,192 and 16,384 prompt tokens. At 16,384 tokens that is **3.974 → 4.762 s TTFT** and **51.05 → 51.81 tok/s decode**. Model-load device memory fell from **17.88 to 15.99 GiB** (−1.89 GiB), and reported KV capacity rose from **444,444 to 544,235 tokens** (+22.5%). Capacity is an allocator readout, not a validated maximum context; measured prompts only go to 16,384 tokens.

Quality: both stock runs matched 12/12 greedy outputs and identical teacher-forced logprobs. mx4 matched **7/12** greedy outputs at 96 output tokens, with first divergence at a median of token 29 among the five divergent prompts. Mean teacher-forced NLL rose **0.0078 nats/token** across 334 positions. All three arms scored **24/24 GSM8K** (fixed seed 616; [source revision](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c)); this ceiling-limited sample does not establish quality parity.

**Takeaway:** lower memory use, not a throughput upgrade. The small C1 decode gain did not offset the cold-prefill penalty, and the C8 throughput loss was larger than the variation between stock controls. Not a promotion candidate. No BetterBench, full-context sweep, DSpark, or full quality suite was run. Production returned HTTP 200 after restoration and the launcher checksum matched.

## All-24 follow-up

The 20 remaining NVFP4 banks packed on CPU in `4993.26 s`, with the original four MXFP8 banks reused byte for byte. The all-24 overlay contains `13,051,625,472` bytes of packed expert tensors. See [pack log](pack-all24.log). The paired run uses `QUICK_CONTEXT=1 GSM8K_SIZE=100 bash run-b70.sh stock all24 stock`: same performance and greedy suites, with the fixed GSM8K sample expanded from 24 to 100 in each arm.

[Raw stock → all24 → stock run](run-20261202-214038.CJVEnq/). The native engine logged exactly layers 0–23. Same B70, power cap, launch flags and timing protocol as the four-layer run. All 36 serving trials completed without failed requests or preemptions.

| Concurrency (512 in / 128 out) | Stock out tok/s | all24 out tok/s | Change | Stock → all24 median TTFT | Stock → all24 median TPOT |
|---:|---:|---:|---:|---:|---:|
| 1 | 52.01 | 49.70 | −4.45% | 137.7 → 431.4 ms | 18.29 → 16.87 ms |
| 2 | 89.63 | 74.74 | −16.62% | 206.1 → 644.9 ms | 20.87 → 21.86 ms |
| 4 | 142.91 | 100.09 | −29.96% | 519.3 → 1698.3 ms | 24.60 → 27.04 ms |
| 8 | 215.03 | 121.73 | −43.39% | 650.0 → 2142.7 ms | 32.16 → 49.00 ms |

Cold C1 decode improved 8.4–8.9%, but TTFT was 3.14–3.47× stock. At 16,384 input tokens, decode was **50.98 → 55.27 tok/s** and TTFT **3.971 → 13.544 s**. Model-load device memory fell from **17.88 to 15.47 GiB** (−2.41 GiB), only **0.52 GiB** more savings than the four-layer variant. Reported KV capacity rose from **444,444 to 582,593 tokens** (+31.1%). No tested prompt exceeded 16,384 tokens; the allocator count is not validated usable context.

Quality: **94/100 → 95/100 → 96/100 GSM8K**, with the candidate correct on every case both stock arms got right and incorrect on every case both missed. All24 matched **2/12** greedy output sequences, with median first divergence at token **16.5**. The stock controls matched 12/12. Mean teacher-forced NLL changed by **−0.0091 nats/token** over 334 positions; neither the small logprob panel nor GSM8K establishes overall quality parity. This was transcoding already-quantized experts, not quantizing the original checkpoint.

**Decision:** keep the four-layer build as the better capacity candidate. It captures about **78%** of the all-24 VRAM savings without the severe all-24 prefill and concurrency regressions. Next gates before a capacity recommendation are a broader scored quality suite for mx4 and retrieval near the new context limit. Neither variant was promoted; [production restoration](run-20261202-214038.CJVEnq/restoration.txt) passed and the launcher checksum was unchanged.
