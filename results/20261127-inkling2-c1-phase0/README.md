# Inkling 2 Mini on Arc Pro B70 — Phase 0 & Step 1.1 Results

**Date:** 2026-11-27 / 2026-11-28  
**Tier:** Development tier ([BENCHMARKING_STANDARDS.md](../../BENCHMARKING_STANDARDS.md) §2.1 & §10.1)  
**Hardware:** 1× Intel Arc Pro B70 (32 GB, 275 W cap), VM `b70-dev` (12 vCPUs) on `b70-host` (`Intel Core Ultra 5 250KF Plus`, `powersave` / `balance_performance`, max `5.3 GHz`, not boost-capped).  
**Baseline:** Live 409K/C32 production config (`serve-inkling.sh`, untouched): vLLM `4932e8596a`, plugin `e5f6619` (`sparse-69444`), PyTorch `2.15.0+xpu`, Triton `3.9.0+xpu`, `vllm-xpu-kernels 0.1.17`, driver `26.40.40196.8`, FP8 KV, CUTLASS Xe2 MoE, hybrid prefix SDPA, sparse conv history, `--no-async-scheduling`, `FULL_DECODE_ONLY`, DSpark k=7 probabilistic, schedule `[[1,2,7],[3,32,3]]`.  
**Reversion & Safety:** All experiments ran on isolated loopback `:18080` under `~/inkling-vllm-xpu/c1-opt/` via [hillclimb.sh](hillclimb.sh). Live production launcher and `sparse-69444` were never modified; authenticated smoke + unauthenticated 401 restoration passed after every run.

---

## Summary of Decisions (§10.1)

| Step | Lever | Status | Key Delta vs Baseline |
|---|---|---|---|
| **0.1a** | C1 verify schedule `[[1,2,6],[3,32,3]]` | **ACCEPTED** | Chat C1 **+1.45%** (`109.2 → 110.8`), +30K **+4.26%** (`92.4 → 96.3`), Rand C1 **+2.05%** (`68.5 → 69.9`), +797 KV tok, 8/8 parity |
| **0.1b** | Early-stop Markov drafting (`INK2_DSPARK_EARLY_STOP=1`, stacked on `k=6`) | **ACCEPTED** | Chat C1 **+0.71%** (**111.6**, +2.18% cum.), +30K **+0.71%** (**96.9**, +4.95% cum.), Rand C1 **+0.69%** (**70.4**), Rand C4/C16/C32 **+1.1–1.6%**, +1,695 KV tok (`414,557`), 8/8 parity |
| **0.2a** | Graph-mode CPU+XPU wall-time audit | **COMPLETED** | Unprofiled C1-128 wall `28.33 ms/step` vs `27.05 ms/step` device kernels → `1.28 ms/step` (`4.5%`) host/sync gap |
| **0.2b** | Remove `--no-async-scheduling` | **REJECTED** | Fails 409K boot (`8.37` vs `8.23 GiB` KV); at `MAXLEN=400000`: `0.0%` C1, **−9.5%** Rand C4, −2.0% Chat C32, −10.6K KV tok |
| **0.3** | Cold-prefill bundle (`INK2_FUSED_PREFIX_MERGE=1`, `INK2_FUSED_PREFIX_KV_GATHER=1`, `INK2_PREFILL_SYCL_SORT=1`, `INK2_VEC_SWIGLU=1` for `routes>=1024`, `16 MiB` scratch) | **ACCEPTED** | Cold 131K TTFT **−9.54%** (`46.00 → 41.62 s`), 5-trial Chat C8 **321.4 vs 319.0/317.5** (zero dip), +4,585 KV tok (`416,650`), 8/8 parity |
| **0.3 (sub-lever)** | `INK2_SDPA_SCRATCH_MIB=32` (`win_tok=8192`) | **REJECTED** | Faster 131K TTFT (`41.22 s`, −10.40%) but changes online-softmax chunk boundaries → 1-ULP greedy flip at token 2 of `32771` (`6/8` parity) & shifted +30K AL |
| **1.1** | Dynamic Top-K Markov Shortlist (`K=512..4096`, Step 1.2) | **REJECTED (gated out)** | Chat AL drops **−11.8% to −4.0%** (fails `<2%` gate); do not build Step 1.2 |
| **1.1** | Full drafter quantization (`w8_fp8_all`, `w8_int8_all`, `w4_g32_all`) | **GO for Step 1.3** | `12/12` exact greedy match; `w8_fp8_all` (**+0.20%** chat, −1.30% rand, +0.90% copy), `w4_g32_all` (**−1.32%** chat, −1.10% rand, +1.82% copy) — all pass `<2%` gate |

---

## Step 0.1a — C1 Verify-Length Sweep (`k=5, 6, 7`)

Command (`run-20261127-234757.tBjSbt`):
```bash
QUICK=1 PLUS30K=1 bash hillclimb.sh sched7 sched6 sched5 sched7
```

| Metric | `01-sched7` (k=7) | `02-sched6` (k=6) | `03-sched5` (k=5) | `04-sched7` (k=7) | `k=6` vs `k=7` | `k=5` vs `k=7` |
|---|---:|---:|---:|---:|---:|---:|
| Chat C1 short (tok/s) | 109.24 | **110.82** | **111.35** | 109.23 | **+1.45%** | **+1.94%** |
| Chat C1 short AL | 3.080 | 3.055 | 2.983 | 3.080 | −0.8% | −3.2% |
| Chat C1 +30K (tok/s) | 92.37 | **96.30** | 92.65 | 92.37 | **+4.26%** | +0.30% |
| Chat C1 +30K AL | 3.329 | 3.285 | 3.080 | 3.329 | −1.3% | −7.5% |
| Random C1 (tok/s) | 68.52 | **69.91** | **71.25** | 68.50 | **+2.05%** | **+4.01%** |
| Chat C8 / C32 | 312.1 / 755.1 | 316.4 / 760.1 | 314.6 / 766.6 | 324.0 / 754.9 | flat / +0.7% | flat / +1.5% |
| KV cache (tok) | 412,065 | 412,862 | 413,946 | 412,065 | +797 | +1,881 |
| Greedy parity | ref | 8/8 | 8/8 | 8/8 | PASS | PASS |

Raw dump: [step01a_sweep_dump.txt](step01a_sweep_dump.txt).

---

## Step 0.1b — Early-Stop Markov Drafting (`INK2_DSPARK_EARLY_STOP=1`)

Patch: [dspark-early-stop.patch](dspark-early-stop.patch) (computes conservative safe per-graph `active_k` from `DFlashCudaGraphManager._decode_descs` + `build_dynamic_sd_schedule_lookup`, slicing `sample_indices`, `compute_base_logits`, `markov_head.context`, and the Markov loop to `active_k`).

Command (`run-20261128-005414.NeZXHa`):
```bash
QUICK=1 PLUS30K=1 SCHEDULE='[[1,2,6],[3,32,3]]' bash hillclimb.sh early-ctl early-cand early-ctl
```

Log confirmed: `Inkling2 DSpark early-stop active_k by graph num_reqs: {1: 6, 2: 6, 3: 3, ..., 16: 3}`.

| Metric | `01-early-ctl` | `02-early-cand` | `03-early-ctl` | Delta vs `k=6` ctl |
|---|---:|---:|---:|---:|
| Chat C1 short (tok/s) | 110.86 | **111.62** | 110.81 | **+0.71%** |
| Chat C1 short AL | 3.0554 | 3.0554 | 3.0554 | 0.00% (exact) |
| Chat C1 +30K (tok/s) | 96.28 | **96.94** | 96.25 | **+0.71%** |
| Random C1 (tok/s) | 69.94 | **70.38** | 69.86 | **+0.69%** |
| Random C4 / C8 / C16 / C32 | 164.7 / 233.5 / 312.8 / 394.8 | **167.7** / 234.1 / **315.9** / **402.1** | 165.4 / 246.6 / 312.2 / 397.5 | +1.6% / flat / +1.1% / +1.5% |
| Chat C8 / C32 | 319.7 / 772.4 | 318.0 / 768.3 | 323.8 / 754.4 | flat / within noise |
| KV cache (tok) | 412,862 | **414,557** (`8.28 GiB`) | 412,862 | **+1,695** |
| Greedy parity | ref | 8/8 | 8/8 | PASS |

Raw dump: [step01b_early_stop.txt](step01b_early_stop.txt).

---

## Step 0.2 — Host Gap Audit & Async Scheduling

- **Step 0.2a (`run-20261128-003503.Ln3uj7`, [cpu_xpu_summary.json](cpu_xpu_summary.json)):** Unprofiled C1-128 steady-state: 256 tokens in `1.5298 s` (`53` drafts + `1` prefill = `28.33 ms/step`) vs `27.05 ms/step` summed device kernels (`108.20 ms / 4 iters`) = **`1.28 ms/step` (`4.5%`) host/sync gap**. Outside Kineto's first-step flush stall on `urEnqueueGraphExp`, `aten::to` / `aten::_to_copy` (synchronous D2H under `--no-async-scheduling`) is the largest CPU op during GPU idle gaps.
- **Step 0.2b (`run-20261128-023047.cH6oiJ` at 409K, failed boot; `run-20261128-024238.GYOQmU` at `MAXLEN=400000`, [step02b_async.txt](step02b_async.txt)):**
  - At 409K: failed boot (`8.37 GiB` needed vs `8.23 GiB` available, estimated max len `401,664`).
  - At `MAXLEN=400000` (`async-ctl async-cand async-ctl`): Chat C1 `108.98 / 109.01 / 109.02` (`0.0%`), +30K `92.29 / 92.28 / 92.24` (`0.0%`), Chat C32 `765.5 / 751.5 / 767.9` (−2.0%), Random C4 `163.3 / 147.2 / 162.1` (**−9.5%**), KV `401,473` (−10.6K), parity `8/8`. **Rejected.**

---

## Step 0.3 — Cold Prefill Bundle & C8 Variance Diagnosis

**C8 dip root cause:** Hybrid prefix SDPA kernels (`INK2_FUSED_PREFIX_MERGE`, `INK2_FUSED_PREFIX_KV_GATHER`) only execute for `seq_len > 1024 + nt + 64`, so they are never called during `chatc-8` (~40–300 token prompts). Prior single-trial `chatc-8` runs had a 6–10% spread on identical controls (`304.5–334.3 tok/s`) driven by HTTP thread draining overlap and acceptance-length jitter (`2.31–2.44`).

**On-device unit tests & microbenchmarks** ([test_step03_kernels.py](test_step03_kernels.py), `run-20261128-031551.ctGwxm`):
- `moe_route_sort` (`routes > 256` SYCL 3-pass vs PyTorch `argsort`/`scatter_add_`): **2.42×** at 64 tok (`79.9 → 33.0 µs`), **2.80×** at 512 tok (`189.0 → 67.4 µs`), **1.33×** at 2048 tok (`243.4 → 183.5 µs`). Exact counts & permutation.
- `fused_swiglu_interleaved_vec` (8 pairs/item 128-bit load/store): **bitwise-exact** vs scalar; **1.24×** at `rows=4096` (`175.4 → 141.7 µs`), **1.50×** at `rows=16384` (`817.8 → 543.8 µs`, `138.5 → 208.2 GB/s`), slower at `rows=64` (`12.5` vs `9.6 µs`) → gated on `routes >= 1024`.

**Clean Verification ABA** (`run-20261128-035742.yYhLJ0`, [step03_clean_prefill.txt](step03_clean_prefill.txt), `16 MiB` scratch, `routes >= 1024` SwiGLU):

| Metric | `01-prefill-ctl` | `02-prefill-all` | `03-prefill-ctl` | Delta |
|---|---:|---:|---:|---:|
| **Cold 131K TTFT median (s)** | 45.969 | **41.615** | 46.034 | **−4.39 s (−9.54%)** |
| Cold 131K first-token IDs / cached | match / 0 | match / 0 | match / 0 | PASS |
| Chat C1 short (tok/s) | 109.14 | 109.11 | 109.15 | 0.0% |
| Chat C1 +30K (tok/s) | 92.44 | 92.34 | 92.42 | −0.1% |
| **5-trial Chat C8 median (tok/s)** | 318.96 | **321.38** | 317.50 | **+1.0%** (mean `321.9` vs `319.0/316.4`) |
| KV cache (tok) | 412,065 | **416,650** (`8.32 GiB`) | 412,065 | **+4,585** |
| Greedy parity | ref | **8/8** | **8/8** | PASS |

---

## Step 1.1 — Offline Drafter Compression Simulation

Script: [sim_drafter_compression.py](sim_drafter_compression.py) (`run-20261128-003503.Ln3uj7`, [sim_drafter_compression.json](sim_drafter_compression.json)). Real in-process vLLM rejection sampling on 6 chat prompts (256 tok), 4 random 512-tok prompts (128 tok), and 2 exact-copy ID prompts (128 tok), `temperature=0, ignore_eos=True`. All 24 configs achieved **12/12 exact greedy token identity** (100% lossless).

| Config | Chat AL (Δ%) | Rand AL (Δ%) | Copy AL (Δ%) | `<2%` Gate |
|---|---:|---:|---:|---|
| `baseline_bf16` | 3.0936 (+0.00%) | 4.0000 (+0.00%) | 2.3214 (+0.00%) | baseline |
| `topk_512` | 2.7293 (−11.78%) | 4.0000 (+0.00%) | 2.1833 (−5.95%) | FAIL |
| `topk_1024` | 2.7950 (−9.65%) | 4.0301 (+0.75%) | 2.2017 (−5.16%) | FAIL |
| `topk_2048` | 2.9047 (−6.11%) | 4.0000 (+0.00%) | 2.3214 (+0.00%) | FAIL |
| `topk_4096` | 2.9715 (−3.95%) | 4.0000 (+0.00%) | 2.3423 (+0.90%) | FAIL |
| `w8_int8_all` | **3.1060 (+0.40%)** | **3.9481 (−1.30%)** | **2.2807 (−1.75%)** | **PASS** |
| `w8_fp8_all` | **3.0998 (+0.20%)** | **3.9481 (−1.30%)** | **2.3423 (+0.90%)** | **PASS** |
| `w4_g32_lmhead` | 3.0690 (−0.80%) | 3.8623 (−3.44%) | 2.3853 (+2.75%) | rand −3.4% |
| `w4_g32_layers` | 3.0754 (−0.59%) | 3.9412 (−1.47%) | 2.4528 (+5.66%) | **PASS** |
| `w4_g32_fold` | 3.1270 (+1.08%) | 4.0000 (+0.00%) | 2.3636 (+1.82%) | **PASS** |
| `w4_g32_all` | **3.0528 (−1.32%)** | **3.9559 (−1.10%)** | **2.3636 (+1.82%)** | **PASS** |
| `w4_g16_all` | 2.9923 (−3.27%) | 3.7535 (−6.16%) | 2.3853 (+2.75%) | FAIL |

**Next (Phase 1 Step 1.3 & 1.4):** Skip Step 1.2 (Top-K Markov shortlist); build high-bandwidth W4A16 (group-32 INT4) / W8A16 (per-channel FP8/INT8) drafter kernels covering `lm_head`, the 3 draft layers, and `fold_weight` (`2.17 → 0.61 GB/step`, est. +10–11% short C1, net ~180 MB VRAM freed) plus fused drafter `_RMSNorm`.
