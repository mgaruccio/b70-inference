# Inkling 2 Mini on Arc Pro B70 — Phase 1 (Lossless Drafter Compression) Results

**Date:** 2026-11-28  
**Tier:** Development tier ([BENCHMARKING_STANDARDS.md](../../BENCHMARKING_STANDARDS.md) §2.1 & §10.1)  
**Hardware:** 1× Intel Arc Pro B70 (32 GB, 275 W cap) on `b70-dev`.  
**Branch:** `vllm-inkling2-xpu` `c1-opt/phase1` (`eeb65d1`, default-off `INK2_DRAFT_QUANT` / `INK2_DRAFT_FUSED_NORM`).  
**Baseline (`phase1-ctl`):** Phase 0 accepted candidate (`[[1,2,6],[3,32,3]]`, `INK2_DSPARK_EARLY_STOP=1`, Step 0.3 cold-prefill bundle, BF16 drafter, 409K/C32).  
**Candidate (`phase1-w4`):** Identical + `INK2_DRAFT_QUANT=w4` (group-32 INT4 on drafter-only `lm_head`, 3 draft layers, and `fold_weight`, keeping target `lm_head` unmodified BF16/FP32) + `INK2_DRAFT_FOLD_GEMV=1` (coalesced Triton W4-g32 GEMV for `K=256, M<=2`; oneDNN `int4_gemm_w4a16` for all other shapes) + `INK2_DRAFT_FUSED_NORM=1` (fused Triton `rms_norm` / `fused_add_rms_norm_`).

---

## Isolated Microbenchmarks

1. **oneDNN `int4_gemm_w4a16` / `fp8_gemm_w8a16` (`run-20261128-042006.u06DBu`, [bench_drafter_quant.py](bench_drafter_quant.py)):**
   - All shapes passed `XPUGraph` capture & bitwise replay (`graph=True`) with `rel_err <= 0.0077` (1 BF16 ULP).
   - `lm_head` (`M=6, 201024×2304`): `1581.8 → 493.0 µs` (`528.5 GB/s`, **3.21×**).
   - `gate_up_proj` (`M=8, 18432×2304`): `162.0 → 44.1 µs` (`541.9 GB/s`, **3.68×**).
   - `down_proj` (`M=8, 2304×9216`): `85.5 → 27.7 µs` (`431.0 GB/s`, **3.09×**).
2. **Coalesced Triton W4-g32 `fold_weight` GEMV + Fused Drafter Norm (`run-20261128-042421.AAPoMs`, [test_phase1_kernels.py](test_phase1_kernels.py)):**
   - `fold_weight` (`M=1, 201024×256`): `195.2 µs` BF16 / `166.9 µs` oneDNN W4 → **`56.2 µs`** Triton W4 (**`522.4 GB/s`**, **3.48×** vs BF16, **2.97×** vs oneDNN, `graph=True`).
   - `fold_weight` (`M=2`): `198.6 → 90.6 µs` (**2.19×** vs BF16, **1.90×** vs oneDNN). Crossover to oneDNN at `M >= 4`.
   - `fused_add_rms_norm_` (`(8, 2304)`): `55.3 → 17.5 µs` (**3.17×**, `err_r = err_x = 0.0000`).
   - Combined isolated C1 drafter savings: **`~2.79 ms/step`** (`~2.52 ms` GEMMs + `~0.27 ms` norms).

---

## Serving Confirmation ABA (409,000 Context, C32)

Command (`run-20261128-045243.xqj7S4`, [phase1_w4_confirm.txt](phase1_w4_confirm.txt)):
```bash
QUICK=1 PLUS30K=1 bash hillclimb.sh phase1-ctl phase1-w4 phase1-ctl
```

| Metric | `01-phase1-ctl` | **`02-phase1-w4`** | `03-phase1-ctl` | Delta vs Phase 0 ctl | Cumulative vs live `109.2` |
|---|---:|---:|---:|---:|---:|
| **Chat C1 short (tok/s)** | 111.71 | **`120.98`** | 111.82 | **+8.25%** | **+10.75%** |
| Chat C1 AL | 3.055 | 3.018 | 3.055 | −1.2% | −2.0% |
| **Chat C1 +30K (tok/s)** | 96.99 | **`98.29`** | 97.05 | **+1.31%** | **+6.41%** |
| **Random C1 (tok/s)** | 70.67 | **`75.41`** | 70.84 | **+6.58%** | **+10.07%** |
| **Chat C32 aggregate** | 759.5 | **`773.6`** | 771.6 | **+1.1%** | **+2.5%** |
| Random C4 / C16 / C32 | 167.4 / 321.8 / 407.3 | **`176.6` / `324.5` / `408.1`** | 154.2 / 322.0 / 410.4 | +9.8% / +0.8% / flat | +7.5% / +3.7% / +2.6% |
| Chat C8 / Random C8 | 331.2 / 252.5 | `326.2` / `242.0` | 317.4 / 244.2 | within noise | +2–3% |
| KV cache (409K cap) | 418,744 (`8.36 GiB`) | **`410,806` (`8.21 GiB`, 1.00×)** | 418,744 | fits 409K | fits 409K |
| Startup time | 27 s | **23 s** | 24 s | −2 s | — |
| Greedy parity | ref | **8/8 exact** | **8/8 exact** | PASS | PASS |

**Note on `phase1-w8` (`run-20261128-042657.UklbdB`, [phase1_w4_partial.txt](phase1_w4_partial.txt)):** Failed boot at 409,000 tokens (`8.04 GiB` available vs `8.17 GiB` needed, est. max len `402,048`) due to the +463 MB FP8 `lm_head` copy. Rejected for 409K serving; `phase1-w4` is both faster and fits 409K cleanly.

**Verdict:** `phase1-w4` is **ACCEPTED under §10.1**. Production restoration verified after every run.
