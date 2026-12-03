# Inkling all-24 HF-INT4-G16 on Arc Pro B70 — next-session handoff

**Start here:** All 24 routed expert banks already serve from HF-INT4-G16 on the real looped Inkling 2 Mini model. The new grouped XMX kernel recovered much of the original G16 prefill loss, but still trails stock. The next task is kernel profiling and tuning, **not** another conversion. Keep all 24 banks packed, retain the small-batch decode gain and VRAM savings, and aim for near-stock prefill and eight-request throughput. Model-quality scoring is out of scope for this stage; numerical correctness and XPU graph replay are not. Nothing was promoted; the unchanged production service was restored and returned HTTP 200 at the end of the last run.

## Known-good state

- Model: `thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7`. Experts came from the public NVFP4 (layers 0–19) and MXFP8 (20–23) release, **not** an original BF16 checkpoint. The [request for original weights](https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/4#6b106f7fa07c3672515d3d1d) is separate from this kernel work. Dense weights and routing semantics remain unchanged. The 12-layer core is visited three times.
- Source pins: SergiioB HF-INT4-G16 `6dbc774196582d4dae76540675351be4d8d65940`; Inkling XPU adapter `795eec8`; grouped-XMX candidate `b29e217` (`pi/inkling-g16-xmx`, linked worktree under `../.pi-worktrees/vllm-inkling2-xpu/inkling-g16-xmx` relative to this checkout's root). If the worktree is gone, apply the [G16 adapter patch](../20261202-inkling2-g16/inkling-xpu-g16.patch) to Inkling XPU `cd76259`, then the [XMX patch](inkling-xpu-xmx.patch). Both patches and benchmark evidence are in this repository; the original performance work is at `91773639`.
- On `b70-dev`, scratch root is `~/inkling-vllm-xpu/experiments/20261202-inkling-g16`. `all24/` is the existing packed overlay, `plugin-xmx/` the staged candidate, and `upstream/` the pinned package used at runtime. Reuse these, or stage another scratch copy for tuning. Do not install into the production venv or change the live launcher. Confirm another short exclusive GPU window before pausing production; the runner takes the GPU lock and restores `inkling-inference.service` on exit.
- Entry points: `src/vllm_inkling2_xpu/moe_g16.py` dispatches the two expert GEMMs; `src/vllm_inkling2_xpu/ops/moe_g16_xmx.py` builds the device routing layout and runs packed BF16 DPAS. `INK2_G16_XMX_MIN_TOKENS=512` is the **tested** threshold, not a tuned crossover. Unset/`0` uses the original G16 path; the serving benchmark sets this via `BENCH_XMX_MIN_TOKENS`.

## What we measured

Single 275 W B70; Torch 2.15 XPU, Triton 3.9 XPU, vLLM 0.34 XPU; FP8 KV, 32,768 configured context, full decode graphs, no speculation or prefix caching. These are development results, not a full benchmark or quality suite.

| Metric | Stock NVFP4/MXFP8 | All-24 vector G16 | All-24 XMX G16 |
|---|---:|---:|---:|
| 16K cold TTFT | 3.97 s | 13.55 s | **7.34 s** |
| 16K cold single-stream decode | 51.01 tok/s | 55.03 tok/s | **54.90 tok/s** |
| Serving output at C=8 (512 in / 128 out) | 213.64 tok/s | 121.67 tok/s | **148.64 tok/s** |
| Static model-load VRAM | 17.88 GiB | 15.47 GiB | **15.47 GiB** |

XMX cuts 16K TTFT 46% and raises C=8 throughput 22% vs vector G16. It still has 85% higher 16K TTFT and 30% lower C=8 throughput than stock. The roughly 8% single-stream decode gain vs stock is worth preserving, not the main tuning target. The candidate's reported KV capacity was 588,029 tokens (stock 444,444); that is an allocator number, **not** a tested maximum context. Longest tested prompt was 16,384 tokens. All 25 focused tests passed (including changed-routing graph replay); all 48 serving trials completed without failures or preemptions.

## Resume here

1. **Profile the grouped XMX path before changing it.** Start with [the real-bank replay](replay_moe.py), core layer 6 and tail layer 20, identical seeded inputs and routes, warmed XPU-event timings. In the old vector path, the two GEMMs were **29.8 of 30.8 ms** at M=2,048; buckets and both rotations were only **0.5 ms**. With XMX the core forward is **14.8 ms**, vs **5.2 ms stock**. There is not yet a stage breakdown for the *new* path. Measure its routing/layout, rotation/cast, gate-up GEMM, SwiGLU, down GEMM, and combine before deciding whether packed loads, unpack/DPAS feeding, tile occupancy, or another step is limiting it.
2. **Measure the crossover and try one candidate at a time.** Add M=32, 128 and 256 to the replay (prior M=1, 8, 16, 64, 512, 1024, 2048). Log rows per expert as well as total M. Forcing the current XMX tile at M=8–64 was slower; don't just lower the threshold. Tune the large-M packed GEMM first. If needed, try a smaller XMX tile for medium batches or a separate small-M improvement; C=8 decode still takes the vector path today. Do not add a resident BF16 weight copy.
3. **Retest accuracy of the kernel, then serving.** Check FP32 projection reference and existing G16 agreement, invalid/padded routes, and changed-routing graph replay. For performance, bracket the new candidate with the current XMX control on the same B70, also retaining a stock reference. Repeat the loopback smoke, C=1/2/4/8 sweep and cold 512/8K/16K probes; confirm all 24 banks and new dispatch, retain raw artifacts, and restore production. Do not deploy or run a model-quality suite for this stage.

### Reproduce the current serving comparison

On `b70-dev`, after confirming the test window and verifying the scratch files above (runner: [run-b70.sh](../20261202-inkling2-g16/run-b70.sh)):

```bash
base=$HOME/inkling-vllm-xpu/experiments/20261202-inkling-g16
INKLING_BENCH_PLUGIN="$base/plugin-xmx" BENCH_XMX_MIN_TOKENS=512 \
  SKIP_QUALITY=1 QUICK_CONTEXT=1 bash "$base/run-b70.sh" all24 all24-xmx all24 stock
```

[Full benchmark report](README.md) · [Raw serving study](run-20261202-235410.Sq8Ica/) · [Vector stage timings](replay.log) · [XMX replay and parity](xmx-replay.log) · [Original transcode results](../20261202-inkling2-g16/README.md)
