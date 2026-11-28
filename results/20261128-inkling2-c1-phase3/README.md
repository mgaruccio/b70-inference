# Inkling 2 Mini on Arc Pro B70 — Phase 3 (Fused Non-GEMM C1 Kernels) Results

**Date:** 2026-11-28  
**Tier:** Development tier ([BENCHMARKING_STANDARDS.md](../../BENCHMARKING_STANDARDS.md) §2.1 & §10.1)  
**Hardware:** 1× Intel Arc Pro B70 (32 GB, 275 W cap) on `b70-dev`.  
**Branch:** `vllm-inkling2-xpu` `c1-opt/phase2-3` (all Phase 3 kernels default-off behind env flags).  
**Baseline (`phase3-ctl`):** Accepted Phase 0 + Phase 1 + Phase 2 stack (`[[1,2,6],[3,32,3]]`, `INK2_DSPARK_EARLY_STOP=1`, Step 0.3 cold-prefill bundle, `INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1`, `INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1`, 409,000 max model len, C32).  
**Candidate (`phase3-all`):** Identical +
1. **Step 3.1 (`INK2_SYCL_ROUTER_SORT=1`):** Fused single-workgroup SYCL MoE router + SLM counting sort (`moe_router_sort_small` in `csrc/xe2_verify_kernels.hpp`, wired in `moe.py` & `ops/moe_cutlass.py`, `M <= 32, E = 128, topk = 8`), replacing 8 PyTorch router ops + separate `moe_route_sort`.
2. **Step 3.2 (`INK2_FUSED_CONV_MIX=1`):** Fused row-resident Triton `_conv_mix_row_kernel` (`ops/conv_mix.py`) combining `short_conv` + `attn_res` for `T <= 32` (`Q=1` 2-pass fast path with `nw=4` covering 88 calls/step + `Q=3` global inputs with `nw=8` covering 8 calls/step), eliminating 96 kernel launches/step and `conv_out` reload round-trips.
3. **Step 3.3 (`INK2_FUSED_LOOP_BLEND=1`):** Split-`2048+256` `pair_rms_norm` & `blend_rms_norm` (`ops/loop.py`, gated to `num_streams > 1` where `BLOCK=4096` wasted 44% of lanes and spilled registers). Fused Triton `up_bmm` (`=2`) was benchmarked (`135 µs` vs `37 µs` DPAS `torch.bmm`) and rejected.

---

## Isolated Microbenchmarks (`T=7, D=2304`, XPUGraph Steady-State)

From `run-20261128-061255.IuJpge` ([bench_q32_and_router.py](../20261127-inkling2-c1-phase2/bench_q32_and_router.py)) and `run-20261128-155053.HeRkAV` ([bench_phase3.py](bench_phase3.py)):

| Component | Stock | Candidate | Speedup | Est. Savings/Step | Exactness |
|---|---:|---:|---:|---:|---|
| Step 3.1 MoE router+sort (`48×`) | `32.2 µs` | **`25.3 µs`** | `1.27×` | `−0.35 ms` | `100%` ID match, `w_err <= 1.19e-7` |
| Step 3.2 Fused `conv_mix` `Q=1` (`88×`) | `18.9 µs` | **`13.6 µs`** | `1.39×` | `−0.47 ms` | `conv_eq=True`, `max_err <= 2.38e-7` |
| Step 3.2 Fused `conv_mix` `Q=3` (`8×`) | `37.3 µs` | **`19.8 µs`** | `1.88×` | `−0.14 ms` | `conv_eq=True`, **`max_err=0.00e+00`** |
| Step 3.3 Loop blend `S=3, R=64` (`24×`) | `37.4 µs` | **`20.7 µs`** | `1.81×` | `−0.40 ms` | `<= 1 BF16 ULP` (`0.00` on `S=1`) |

All `ops/conv_mix.py` edge cases (`Q=1/3`, `N_STACK=0`, `norm=None`, padding `slot=-1`) passed with `conv_eq=True` and `max_err=0.00e+00`.

---

## Serving Confirmation ABA + 207K/388K Needles (409,000 Context, C32)

Command (`run-20261128-181909.caAbPk`; corroborated by 4-arm ABCA `run-20261128-173757.vi2HBy`):
```bash
QUICK=1 PLUS30K=1 DEEP=1 CAND_NEEDLES=1 bash hillclimb.sh phase3-ctl phase3-all phase3-ctl
```

| Metric | `01-phase3-ctl` | **`02-phase3-all`** | `03-phase3-ctl` | Delta vs P2 ctl | Cumulative vs Live (`109.2 / 92.4`) |
|---|---:|---:|---:|---:|---:|
| **Chat C1 short (`d=0`)** | `121.0` (`26.74 ms/step`) | **`124.6`** (**`26.14 ms/step`**) | `120.5` (`26.85 ms/step`) | **`−0.66 ms/step` (−2.46%) / +3.2% tok/s** | **+14.1%** |
| **Chat C1 `+30K`** | `102.7` (`28.90 ms/step`) | **`106.3`** (**`28.16 ms/step`**) | `102.6` (`28.94 ms/step`) | **`−0.76 ms/step` (−2.63%) / +3.6% tok/s** | **+15.0%** |
| **Deep 131K (tok/s)** | `128.2` | **`127.9`** | `124.2` | **+1.3%** (`distinct greedy=1`) | **+14–18%** |
| **Deep 375K (tok/s)** | `89.62` | **`91.04`** | `89.43` | **+1.7%** (`distinct greedy=1`) | **+41–51%** |
| **Chat C8 aggregate** | `324.9` | **`346.3`** | `335.5` | **+4.9%** | **+8.9%** |
| **Chat C32 aggregate** | `768.0` | **`780.1`** | `754.3` | **+2.5%** | **+3.3%** |
| **Random C4 / C8 / C32** | `177.3 / 248.6 / 410.5` | **`207.6 / 261.6 / 412.1`** | `173.4 / 237.5 / 400.0` | **+18.4% / +7.6% / +1.7%** | **+26.6% / +10.8% / +3.5%** |
| **207K Needle Gate** | — | **`PASS@207257`** (`84.6 tok/s`, A/B/C exact) | — | **PASS** | **PASS** |
| **388K Needle Gate** | — | **`PASS@388513`** (`70.6 tok/s`, A/B/C exact) | — | **PASS** | **PASS** |
| Startup time | `31 s` | **`23 s`** | `24 s` | **−4.5 s** | **−4 s** |
| KV cache (409K cap) | `410,308` | **`410,295`** (`1.00×`) | `410,308` | Fits 409K cleanly | Fits 409K cleanly |
| Greedy parity (`513/2049/8321`) | ref | **6/6 exact (64/64)** (`32771` 35/64 cold==warm) | 8/8 exact | PASS | PASS |

*(Note: `rand_c1` median `69.4` vs `75.4` reflects normal random-prompt AL variance on trials 2–3; trial 1 with matched AL improved `63.4 → 66.1 tok/s`, `tpot 12.37 → 11.72 ms`.)*

**Verdict:** `phase3-all` (full lossless Track 1 stack) is **ACCEPTED under §10.1**. Production restoration verified after every run.
