# Inkling 2 Mini on Arc Pro B70 — Lossless Track 1 Final Stacked Comparison & Promotion

**Date:** 2026-11-28  
**Tier:** Pre-Publication Standard-Protocol Paired Comparison ([BENCHMARKING_STANDARDS.md](../../BENCHMARKING_STANDARDS.md) §4, §6, §7, §8; BetterBench 20-pass §5 is not installed on the offline `b70-dev` guest, so labeled Development / Pre-Publication Standard Sweep).  
**Hardware:** 1× Intel Arc Pro B70 (32 GB GDDR6, `275 W` power cap) on `b70-dev` (`Linux 6.17`, driver `26.40`).  
**Model:** `thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7`, target BF16/NVFP4/MXFP8 unmodified (strictly lossless target model), FP8 attention KV cache, `409,000` max model len, `max-num-seqs=32`, `--no-async-scheduling`.

---

## Baseline vs Track 1 Final Bundle

- **Baseline (`live-stock`):** Prior production `serve-inkling.sh` (`~/inkling-vllm-xpu/sparse-69444`, DSpark `k=7` schedule `[[1,2,7],[3,32,3]]`, `INK2_CUTLASS_MOE=1 INK2_HYBRID_PREFIX_SDPA=1 INK2_SPARSE_CONV_HISTORY=1`).
- **Candidate (`track1-final`):** `vllm-inkling2-xpu` branch `c1-opt/phase2-3` @ `26cf446` + `vllm` `c1-opt/early/sparse` (immutable production stage `~/inkling-vllm-xpu/c1-track1-20261128/`, AOT `_inkling_nvfp4_xe2.cpython-312-x86_64-linux-gnu.so` SHA256 `a65387cef5e63208fd08c3eb226fccf3a380928c8fb3d15a6bcc7660efaa3a04`):
  - **Phase 0:** `[[1,2,6],[3,32,3]]` C1 schedule, `INK2_DSPARK_EARLY_STOP=1`, cold-prefill bundle (`INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1`).
  - **Phase 1 (Lossless Drafter Compression):** `INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1` (group-32 INT4 drafter weights + coalesced Triton W4-g32 `fold_weight` GEMV + fused Triton drafter norms; target `lm_head` untouched).
  - **Phase 2 (High-Bandwidth Xe2 Verify Attention):** `INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1` (single-pass `q32_4x1` CUTLASS Xe2 DPAS FP8 prefix verify with FP32 `ElementO` & `FastVerifyEpilogue`, paired with exact `BLOCK_N=32`, `tail_splits=num_splits`, `BLOCK_D=32` tail & combine).
  - **Phase 3 (Fused Non-GEMM C1 Kernels):** `INK2_SYCL_ROUTER_SORT=1` (fused SYCL router + SLM counting sort), `INK2_FUSED_CONV_MIX=1` (fused row-resident `short_conv + attn_res` for `Q=1/3`), `INK2_FUSED_LOOP_BLEND=1` (split-`2048+256` loop blend for `S > 1`).

---

## Part A — Interleaved 3-Arm Paired Serving & Concurrency Suite (`run-20261128-200733.0YGwJV`)

Command (prefix caching enabled, matching live serving):
```bash
QUICK=1 PUB_BENCH=1 PLUS30K=1 DEEP=1 COLD=1 CAND_NEEDLES=1 \
  bash hillclimb.sh live-stock track1-final live-stock
```

### Interactive Chat, Deep Context, Cold 131K TTFT, Needles & Capacity

| Benchmark | `01-live-stock` | **`02-track1-final`** | `03-live-stock` | **Paired Delta vs Live** |
|---|---:|---:|---:|---:|
| **Chat C1 short (`d=0`)** | `109.2` (`30.29 ms/step`, `AL 3.080`) | **`125.1 tok/s`** (**`26.04 ms/step`**, `AL 3.167`) | `109.2` (`30.31 ms/step`, `AL 3.080`) | **+14.56% tok/s (`−14.06%` step)** |
| **Chat C1 `+30K`** | `92.4` (`33.68 ms/step`, `AL 3.329`) | **`106.3 tok/s`** (**`28.14 ms/step`**, `AL 3.126`) | `92.4` (`33.70 ms/step`, `AL 3.329`) | **+15.04% tok/s (`−16.47%` step)** |
| **Deep `131K` decode** | `96.42` (`distinct=1`) | **`131.75 tok/s`** (`distinct=1`) | `96.00` (`distinct=1`) | **+36.95%** |
| **Deep `375K` decode** | `65.00` (`distinct=1`) | **`85.16 tok/s`** (`distinct=1`) | `64.96` (`distinct=1`) | **+31.06%** |
| **Cold `131K` TTFT** | `46.02 s` | **`41.49 s`** | `46.04 s` | **−9.87%** |
| **Chat `C=8` aggregate** | `328.7` (`AL 2.367`) | **`339.9 tok/s`** (`AL 2.330`) | `321.2` (`AL 2.367`) | **+4.6%** |
| **Chat `C=32` aggregate** | `752.8` (`AL 2.401`) | **`761.8 tok/s`** (`AL 2.347`) | `755.3` (`AL 2.388`) | **+1.0%** |
| **207K Needle Gate** | — | **`PASS@207257`** (`84.6 tok/s`, A/B/C exact) | — | **PASS** |
| **388K Needle Gate** | — | **`PASS@388513`** (`70.7 tok/s`, A/B/C exact) | — | **PASS** |
| **KV Cache (409K cap)** | `412,065` (`1.01×`) | **`410,295`** (`1.00×`) | `412,065` (`1.01×`) | Fits 409K cleanly (`−0.43%`) |

### §6 `vllm bench serve` Concurrency Sweep (`512/128` Random, Median of 3 Paired Trials)

| Concurrency | Live Out (tok/s) | **Track 1 Out (tok/s)** | Delta | Live Req/s | Track 1 Req/s | Live TTFT (ms) | Track 1 TTFT (ms) | Live TPOT (ms) | Track 1 TPOT (ms) | Live AL | Track 1 AL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C=1`** | `68.5` | **`69.1`** | `+0.9%` | `0.54` | `0.54` | `145.5` | **`138.0`** | `9.17` | `12.58` | `2.34` | `2.05` |
| **`C=2`** | `123.1` | `109.3` | `−11.2%`* | `0.97` | `0.85` | `176.6` | **`166.4`** | `11.91` | `13.35` | `2.53` | `2.05` |
| **`C=4`** | `162.7` | **`178.9`** | **+10.0%** | `1.27` | **`1.40`** | `188.0` | **`176.9`** | `15.43` | `16.11` | `2.25` | `2.19` |
| **`C=8`** | `234.4` | **`252.4`** | **+7.7%** | `1.83` | **`1.97`** | `217.5` | **`207.8`** | `24.69` | **`22.28`** | `2.16` | `2.26` |
| **`C=16`** | `311.1` | **`326.9`** | **+5.1%** | `2.43` | **`2.55`** | `348.0` | `382.1` | `38.12` | **`36.95`** | `2.17` | `2.09` |
| **`C=32`** | `401.6` | **`410.2`** | **+2.1%** | `3.14` | **`3.20`** | `506.3` | `542.9` | `55.52` | **`55.18`** | `2.15` | `2.13` |

*(Zero preemptions across all trials. \*At `C=1/2` random synthetic copy tokens, `k=6` + W4 drafter had lower AL `2.05` vs `2.34/2.53` despite faster TTFT and step latency.)*

---

## Part B — §7 Cold Long-Context Sweep (`run-20261128-210932.EIZMy7`, `--no-enable-prefix-caching`)

Command ([serve_long_sweep.py](serve_long_sweep.py), `1` warmup + `6` measured cold runs per point, `128` output tokens, `temperature=0`, `ignore_eos=True`, `cached_tokens == 0` asserted on all 112 requests, zero preemptions):
```bash
NO_PREFIX_CACHE=1 LONG_SWEEP_ONLY=1 bash hillclimb.sh live-stock track1-final
```

| Prompt Tokens | Live TTFT (s, IQR) | **Track 1 TTFT (s, IQR)** | **TTFT Delta** | Live Decode (tok/s, IQR) | **Track 1 Decode (tok/s, IQR)** | **Decode Delta** | Live AL | Track 1 AL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`512`** | `0.14` (`0.00`) | **`0.13`** (`0.00`) | **−7.1%** | `144.59` (`6.19`) | **`171.46`** (`14.67`) | **+18.58%** | `4.184` | `4.162` |
| **`8,192`** | `1.95` (`0.01`) | **`1.91`** (`0.00`) | **−2.1%** | `145.94` (`15.18`) | **`165.47`** (`18.33`) | **+13.38%** | `4.346` | `3.871` |
| **`16,384`** | `4.04` (`0.00`) | **`3.92`** (`0.00`) | **−3.0%** | `142.46` (`6.46`) | **`164.73`** (`6.96`) | **+15.63%** | `4.269` | `4.196` |
| **`32,768`** | `8.57` (`0.02`) | **`8.19`** (`0.01`) | **−4.4%** | `134.44` (`15.58`) | **`156.46`** (`24.18`) | **+16.38%** | `4.177` | `4.073` |
| **`65,536`** | `19.09` (`0.02`) | **`17.81`** (`0.02`) | **−6.7%** | `123.06` (`3.66`) | **`153.96`** (`4.43`) | **+25.11%** | `4.096` | `3.919` |
| **`122,880`** | `42.14` (`0.01`) | **`38.15`** (`0.01`) | **−9.5%** | `82.79` (`9.31`) | **`125.83`** (`13.69`) | **+51.99%** | `3.202` | `3.555` |
| **`163,840`** | `62.20` (`0.01`) | **`55.45`** (`0.02`) | **−10.9%** | `79.82` (`8.04`) | **`117.77`** (`9.97`) | **+47.54%** | `3.471` | `3.739` |
| **`375,000`** | `213.96` (`0.08`) | **`180.97`** (`0.08`) | **−15.4%** | `55.64` (`16.22`) | **`87.45`** (`20.25`) | **+57.17%** | `3.339` | `3.722` |

---

## Publication Checklist (§2.2)

- [x] Paired baseline (`live-stock`) and candidate (`track1-final`) on same host/day/power cap (`275 W`)
- [x] §4 Environment capture (`environment.txt`, `host.txt`, `launch.txt`, `capacity.txt`)
- [x] §6 `vllm bench serve` concurrency sweep (`C = 1, 2, 4, 8, 16, 32`, 3 trials/point)
- [x] §7 Cold long-context sweep (`512..375,000`, 8 points × 6 measured runs, 128 output tokens, `--no-enable-prefix-caching`, `cached_tokens == 0`)
- [x] §7 Retrieval needle gates (`207K` and `388K` exact 3-code retrieval PASS)
- [x] §8 Speculative decoding metrics (`num_drafts`, `proposed`, `accepted`, `AL`, schedule & drafter quant documented)
- [ ] §5 BetterBench 20-pass paired A/B *(not installed on offline `b70-dev` guest — required before calling results full §2.2 community-publishable)*

---

## Production Rollout & Rollback Path

Promoted per explicit user approval via `promote-c1-track1.sh` (immutable stage `~/inkling-vllm-xpu/c1-track1-20261128/`; prior stage `~/inkling-vllm-xpu/sparse-69444/` left untouched):
- **Live launcher SHA256:** `711fa3ad5785bc77079a61c21e37565581a948b9369ee68dc64265e94afa08ac` (`/home/mike/inkling-vllm-xpu/serve/serve-inkling.sh`)
- **Rollback backup launcher:** `~/inkling-vllm-xpu/serve/serve-inkling.sh.pre-c1-track1-20261128-230112`
- **Promotion artifacts:** `~/inkling-vllm-xpu/c1-opt/promote-track1.DkiEFt/` and `~/cmp/live/20261128-230144-promoted-c1-track1/`
- **Live verification results:**
  - `inkling-inference.service`: `active`, `/health` `200`, unauthenticated `/v1/models` `401`, authenticated `/v1/models` reports `max_model_len=409000`.
  - Authenticated chat & tool-call smoke: **PASS** (`true` / `true`); live development smoke medians **`121.6 tok/s`** short (`58.8 ms` TTFT, `AL 3.167`, vs `107.1 tok/s` prior promotion) and **`103.9 tok/s`** at `+30K` (`143.7 ms` TTFT, `AL 3.126`, vs `90.9 tok/s` prior promotion).
  - Live near-limit **408,744-token prompt + 128 output tokens:** completed in **`208.45 s`** (**−16.1% / −40.0 s** vs prior production `248.48 s`), **`0` preemptions**, `34` drafts, `94` accepted draft tokens.
  - KV cache: **`8.20 GiB` / `410,308` tokens** (`1.00×` concurrency at `409,000`).
  - Instant rollback: copy `serve-inkling.sh.pre-c1-track1-20261128-230112` back over `serve-inkling.sh` and `sudo systemctl restart inkling-inference`.

---

## Retained Raw Artifacts & Upstream Repositories

- **Raw evidence in this directory:**
  - Environment & host: [environment.txt](environment.txt), [host.txt](host.txt)
  - Exact Part A launch commands & table: [partA-launch-live.txt](partA-launch-live.txt), [partA-launch-track1.txt](partA-launch-track1.txt), [partA-summarize.txt](partA-summarize.txt)
  - Exact Part B §7 cold long-context summaries: [partB-summary-live.json](partB-summary-live.json), [partB-summary-track1.json](partB-summary-track1.json), [serve_long_sweep.py](serve_long_sweep.py)
  - Promoted launcher & live 408,744-token verification receipt: [serve-inkling-c1-track1.sh](serve-inkling-c1-track1.sh), [promote-near-limit.json](promote-near-limit.json)
- **Plugin repository (`mgaruccio/vllm-inkling2-xpu`):** `main` & `c1-opt/phase2-3` @ `9873e48`
- **vLLM core DSpark early-stop patch (`mgaruccio/vllm`):** branch `c1-opt/dspark-early-stop` (standalone unified diff at [patches/vllm-inkling2-dspark-early-stop.patch](../../patches/vllm-inkling2-dspark-early-stop.patch))
