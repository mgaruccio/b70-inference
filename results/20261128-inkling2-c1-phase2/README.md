# Inkling 2 Mini on Arc Pro B70 — Phase 2 (High-Bandwidth Xe2 Verify Attention) Results

**Date:** 2026-11-28  
**Tier:** Development tier ([BENCHMARKING_STANDARDS.md](../../BENCHMARKING_STANDARDS.md) §2.1 & §10.1)  
**Hardware:** 1× Intel Arc Pro B70 (32 GB, 275 W cap) on `b70-dev`.  
**Branch:** `vllm-inkling2-xpu` `c1-opt/phase2-3` (default-off `INK2_VERIFY_ATTN_FA2=1`).  
**Baseline (`phase2-ctl`):** Phase 1 accepted stack (`[[1,2,6],[3,32,3]]`, `INK2_DSPARK_EARLY_STOP=1`, Step 0.3 cold-prefill bundle, `INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1`, 409,000 max model len, C32).  
**Candidate (`phase2-fa2`):** Identical + `INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1` — custom single-pass **`q32_4x1`** CUTLASS Xe2 DPAS FP8 prefix verify kernel (`csrc/xe2_verify_kernels.hpp`, `TileShapeQK=<32,16,64>`, `TileShapePV=<32,32,16>`, `TileShapeOutput=<32,128>`, `SubgroupLayoutQK=Layout<4,1,1>`, 0 B SLM, FP32 `ElementO`, custom `FastVerifyEpilogue`) paired with exact relative-bias tail (`BLOCK_N=32`, `tail_splits=num_splits`, `num_stages=2`) and FP32 combine (`BLOCK_D=32`).

---

## Root Cause & Kernel Breakthrough

Stock Triton `_rel_attention_kernel` (`BLOCK_M=16`) and upstream `vllm-xpu-kernels` `cutlass_paged_decode_xe2` (`q_packed=16`) both split speculative verify (`Q_LEN=7/8`, `GQA=21/24`) into **2 Q-tiles**, reading the entire FP8 KV cache twice (`~195 GB/s` stock / `~285 GB/s` upstream FA2).

Our custom `q32_4x1` Xe2 DPAS instantiation handles up to 32 packed Q rows in a **single pass** over FP8 KV with 0 B SLM and 4 subgroups (`SGTileQ=8`, 1024 FP32 accumulators), and `FastVerifyEpilogue` fixes upstream `DecodeFwdEpilogue`'s `q_row = thr_id` assumption (`base_row + lane` from `tOgO`). Live serving uses `LBNHC` `PAGE=128` (`(33679, 128, 8, 128)`, `stride=(262144, 2048, 256, 1)`).

### Isolated Microbenchmarks (`Q_LEN=7/8`, `det=True`, `max_abs <= 1.7e-5` vs FP64 oracle)

| Context | Layout | Stock Triton | `q32_4x1` FA2 Prefix | Speedup | Eff. Bandwidth |
|---:|---|---:|---:|---:|---:|
| 30K | LBNHC (live) | `342.6 µs` | **`205.6 µs`** | **1.67×** | `300 GB/s` |
| 131K | LBNHC (live) | `1393.4 µs` | **`680.3 µs`** | **2.05×** | `395 GB/s` |
| 375K | LBNHC (live) | `3935.2 µs` | **`1849.0 µs`** | **2.13×** | `415 GB/s` (`431 GB/s` prefix) |
| 375K | HND | `3935.2 µs` | **`1743.3 µs`** | **2.26×** | `441 GB/s` (`457 GB/s` prefix) |

Edge-case suite ([test_phase2_edge_cases.py](../20261127-inkling2-c1-phase2/test_phase2_edge_cases.py), `run-20261128-144751.KMRxTg`) passed for both `PAGE=64` and `PAGE=128`: single-split boundaries `128..30080` (`max_abs=0.000031` at 30K), heterogeneous `B=4` variable `q_len` + trailing padding (`pad_zero=True, graph_det=True`), and `C32`.

---

## Serving Confirmation ABAs (409,000 Context, C32)

### 1. Deep Context + 207K/388K Needle Confirmation (`run-20261128-145724.LYcZOk`)
Command:
```bash
QUICK=1 PLUS30K=1 DEEP=1 CAND_NEEDLES=1 bash hillclimb.sh phase2-ctl phase2-fa2 phase2-ctl
```

| Metric | `01-phase2-ctl` | **`02-phase2-fa2`** | `03-phase2-ctl` | Delta vs Phase 1 ctl |
|---|---:|---:|---:|---:|
| **Chat C1 +30K (tok/s)** | `98.4` | **`107.1`** (`113.1` in `gN1faP`) | `98.1` | **+9.0% to +15.0%** |
| **Deep 131K (tok/s)** | `112.3` | **`128.3`** (`128.6` in `gN1faP`) | `112.5` | **+14.1% to +18.1%** (`distinct greedy=1`) |
| **Deep 375K (tok/s)** | `59.05` | **`89.23`** (`89.91` in `gN1faP`) | `60.86` | **+39.4% to +48.8%** (`distinct greedy=1`) |
| **207K Needle Gate** | — | **`PASS@207257`** (`76.2 tok/s`, A/B/C exact) | — | **PASS** |
| **388K Needle Gate** | — | **`PASS@388513`** (`75.4 tok/s`, A/B/C exact) | — | **PASS** |
| Chat C8 / C32 | `343.4 / 771.5` | **`344.4 / 771.3`** | `330.8 / 771.4` | Clean |
| Rand C16 / C32 | `321.7 / 405.3` | **`321.0 / 411.8`** | `326.9 / 408.9` | Clean |
| KV cache (409K cap) | `410,794` (`8.21 GiB`) | **`410,707`** (`8.20 GiB`, `1.00×`) | `410,806` | Fits 409K cleanly |

### 2. Short-Context Bit-Exact Confirmation (`run-20261128-173757.vi2HBy`)
After matching `tail_splits=num_splits` and `BLOCK_D=32` in `_combine_prefix_and_tail_kernel` so `k_prefix == 0` executes the identical Triton IR as stock `_rel_decode_combine_kernel`:

| Metric | `01-phase2-ctl` | **`02-phase2-fa2`** | `04-phase2-ctl` | Note |
|---|---:|---:|---:|---|
| **Chat C1 short (`d=0`)** | `120.9` (`26.72 ms/step`, `AL 3.018`, `512` drafts) | **`120.9`** (`26.76 ms/step`, **`AL 3.018`**, **`512` drafts**) | `121.1` (`26.71 ms/step`, `AL 3.018`) | **6/6 bit-exact text (`ctl==fa2: [True]*6`)**, zero regression |
| **Chat C1 +30K** | `98.3` (`29.96 ms/step`) | **`102.7`** (`28.92 ms/step`, **`−1.04 ms/step`**) | `98.4` (`29.92 ms/step`) | **+4.5% tok/s** (`−3.5%` step time) |
| **Random C1 / C4 / C8** | `75.5 / 174.0 / 254.0` | **`75.2 / 174.6 / 253.5`** | `75.3 / 177.2 / 252.3` | Clean match |
| **Parity (`513/2049/8321`)** | ref | **6/6 exact (64/64)** (`32771` cold==warm, 1-ULP FP32 prefix reduction order tie) | 8/8 exact | PASS |
| **KV cache (409K cap)** | `410,806` | **`410,308`** (`1.00×`) | `410,794` | Fits 409K cleanly |

**Verdict:** `phase2-fa2` is **ACCEPTED under §10.1**. Production restoration verified after every run.
