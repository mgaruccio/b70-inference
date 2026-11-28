#!/usr/bin/env bash
# Production launcher for Inkling 2 Mini on Arc Pro B70 — Track 1 C1-optimized build (2026-11-28).
# Strictly lossless target model (Phase 0 + Phase 1 W4 drafter + Phase 2 Xe2 q32_4x1 verify + Phase 3 fused non-GEMM).
set -euo pipefail
p=$HOME/inkling-vllm-xpu
runtime=$HOME/flint-vllm-spike
weights=$p/weights-ed40e7da625f594fc9c4990f5f66be24873c22d7
driver=$runtime/driver-26.40
VLLM_API_KEY=$(< "$CREDENTIALS_DIRECTORY/api-key")
[[ -n $VLLM_API_KEY ]]
export VLLM_API_KEY
export LD_LIBRARY_PATH=$driver/usr/lib/x86_64-linux-gnu:$driver/usr/lib:$driver/usr/local/lib
export LIBRARY_PATH=$driver/usr/lib/x86_64-linux-gnu:$driver/usr/lib CPATH=$driver/usr/include
export OCL_ICD_VENDORS=$runtime/opencl-vendors
stage=$p/sparse-69444
rel=$p/c1-track1-20261128
export PYTHONPATH=$rel/plugin:$rel/sparse:$runtime/serve
export INK2_CUTLASS_MOE=1 INK2_HYBRID_PREFIX_SDPA=1 INK2_SPARSE_CONV_HISTORY=1
export INK2_DSPARK_EARLY_STOP=1
export INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1
export INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1
export INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1
export INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=1 INK2_FUSED_LOOP_BLEND=1
export TRITON_CACHE_DIR=$stage/triton HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export NEOReadDebugKeys=1 ForcePreemptionMode=3 VLLM_LOGGING_LEVEL=INFO
exec "$stage/.venv/bin/python" -B -m vllm.entrypoints.cli.main serve "$weights" \
    --host 0.0.0.0 --port 8080 --served-model-name inkling-2-mini \
    --middleware flint_auth.FlintAuth \
    --language-model-only --dtype bfloat16 --max-model-len 409000 \
    --max-num-batched-tokens 2048 --gpu-memory-utilization 0.98 --max-num-seqs 32 \
    --block-size 64 --enable-prefix-caching --no-async-scheduling --kv-cache-dtype fp8 \
    --generation-config auto --chat-template "$weights/chat_template.jinja" \
    --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling \
    -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic","num_speculative_tokens_per_batch_size":[[1,2,6],[3,32,3]]}'
