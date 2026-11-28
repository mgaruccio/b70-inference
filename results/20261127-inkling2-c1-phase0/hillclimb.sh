#!/usr/bin/env bash
# b70-dev only. Interleaved A/B harness for Inkling 2 Mini C1 optimization (Phase 0+).
# Runs isolated loopback engines on :18080, holds maintenance.lock, and always restores production.
set -euo pipefail
umask 077
p=$HOME/inkling-vllm-xpu
runtime=$HOME/flint-vllm-spike
stage=$p/sparse-69444
here=$(cd "$(dirname "$0")" && pwd)
weights=$p/weights-ed40e7da625f594fc9c4990f5f66be24873c22d7
live=$p/serve/serve-inkling.sh
svc=inkling-inference.service
out=$(mktemp -d "$here/run-$(date -u +%Y%m%d-%H%M%S).XXXXXX")
py=$stage/.venv/bin/python
candidate_pid=
restore=0
exec 9>"$stage/maintenance.lock"
flock -n 9
printf 'Artifacts: %s\n' "$out"
(($#)) || { echo "usage: $0 ARM..." >&2; exit 2; }

stop_candidate() {
    if [[ -n $candidate_pid ]]; then
        kill -TERM -- "-$candidate_pid" 2>/dev/null || true
        for ((i=0; i<30; i++)); do
            kill -0 -- "-$candidate_pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$candidate_pid" 2>/dev/null || true
        wait "$candidate_pid" 2>/dev/null || true
        candidate_pid=
    fi
}

cleanup() {
    local rc=$?
    trap - EXIT
    trap '' TERM INT HUP
    set +e
    stop_candidate
    if ((restore)); then
        if ! cmp -s "$out/saved-launcher.sh" "$live"; then
            echo 'Production launcher changed unexpectedly; not overwriting it' >&2
            rc=1
        fi
        if sudo -n systemctl start "$svc" && \
           timeout 300 bash "$HOME/cmp/live/live_check.sh" after-c1-opt >"$out/restored.log" 2>&1 && \
           systemctl is-active --quiet "$svc" && \
           [[ $(curl -sS --max-time 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/v1/models) == 401 ]]; then
            echo 'Production restored: authenticated smoke passed and unauthenticated model listing returned 401'
        else
            echo "ERROR: production restoration did not verify; see $out/restored.log" >&2
            rc=1
        fi
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

boot() {
    local arm=$1 dir=$2
    local base='"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"'
    local default_sched='[[1,2,7],[3,32,3]]'
    local sched=${SCHEDULE:-$default_sched}
    local spec="{$base,\"num_speculative_tokens_per_batch_size\":$sched}"
    local -a extra=()
    local -a extra_flags=()
    local use_no_async=1
    local src=$stage

    case "$arm" in
        sched7) spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,7],[3,32,3]]}" ;;
        sched6) spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,6],[3,32,3]]}" ;;
        sched5) spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,5],[3,32,3]]}" ;;
        sched)  [[ -n ${SCHEDULE:-} ]]; spec="{$base,\"num_speculative_tokens_per_batch_size\":$SCHEDULE}" ;;
        sched2) [[ -n ${SCHEDULE2:-} ]]; spec="{$base,\"num_speculative_tokens_per_batch_size\":$SCHEDULE2}" ;;
        early-ctl|early-cand)
            src=$here/early
            [[ -d $src/plugin && -d $src/sparse ]]
            if [[ $arm == early-cand ]]; then
                extra=(INK2_DSPARK_EARLY_STOP=1)
            else
                extra=(INK2_DSPARK_EARLY_STOP=0)
            fi
            ;;
        async-ctl)
            use_no_async=1
            ;;
        async-cand)
            use_no_async=0
            ;;
        profile-cpu-xpu)
            ;;
        paired-ctl|paired-cand|paired-stock)
            src=$here/paired
            [[ -d $src/plugin && -d $src/sparse ]]
            if [[ $arm == paired-stock ]]; then
                extra=(INK2_FUSED_PREFIX_MERGE=0 INK2_FUSED_PREFIX_KV_GATHER=0)
            elif [[ $arm == paired-ctl ]]; then
                extra=(INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=0)
            else
                extra=(INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1)
            fi
            ;;
        prefill-ctl|prefill-paired|prefill-all)
            src=$here/prefill
            [[ -d $src/plugin && -d $src/sparse ]]
            if [[ $arm == prefill-ctl ]]; then
                extra=(INK2_FUSED_PREFIX_MERGE=0 INK2_FUSED_PREFIX_KV_GATHER=0 INK2_PREFILL_SYCL_SORT=0 INK2_VEC_SWIGLU=0 INK2_SDPA_SCRATCH_MIB=16)
            elif [[ $arm == prefill-paired ]]; then
                extra=(INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=0 INK2_VEC_SWIGLU=0 INK2_SDPA_SCRATCH_MIB=16)
            else
                extra=(INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1 INK2_SDPA_SCRATCH_MIB=16)
            fi
            ;;
        phase1-ctl|phase1-w4|phase1-w8|phase1-w8lm)
            src=$here/phase1
            [[ -d $src/plugin && -d $src/sparse ]]
            spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,6],[3,32,3]]}"
            extra=(INK2_DSPARK_EARLY_STOP=1 INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1)
            if [[ $arm == phase1-ctl ]]; then
                extra+=(INK2_DRAFT_QUANT= INK2_DRAFT_FUSED_NORM=0)
            elif [[ $arm == phase1-w4 ]]; then
                extra+=(INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1)
            elif [[ $arm == phase1-w8 ]]; then
                extra+=(INK2_DRAFT_QUANT=w8 INK2_DRAFT_FUSED_NORM=1)
            else
                extra+=(INK2_DRAFT_QUANT=w8lm_w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1)
            fi
            ;;
        phase2-ctl|phase2-fa2)
            src=$here/phase2-3
            [[ -d $src/plugin && -d $src/sparse ]]
            spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,6],[3,32,3]]}"
            extra=(INK2_DSPARK_EARLY_STOP=1 INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1 INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1)
            if [[ $arm == phase2-fa2 ]]; then
                extra+=(INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1)
            else
                extra+=(INK2_VERIFY_ATTN_FA2=0)
            fi
            ;;
        phase3-ctl|phase3-rtr|phase3-conv|phase3-blend|phase3-all)
            src=$here/phase2-3
            [[ -d $src/plugin && -d $src/sparse ]]
            spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,6],[3,32,3]]}"
            extra=(INK2_DSPARK_EARLY_STOP=1 INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1 INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1 INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1)
            if [[ $arm == phase3-ctl ]]; then
                extra+=(INK2_SYCL_ROUTER_SORT=0 INK2_FUSED_CONV_MIX=0 INK2_FUSED_LOOP_BLEND=0)
            elif [[ $arm == phase3-rtr ]]; then
                extra+=(INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=0 INK2_FUSED_LOOP_BLEND=0)
            elif [[ $arm == phase3-conv ]]; then
                extra+=(INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=1 INK2_FUSED_LOOP_BLEND=0)
            elif [[ $arm == phase3-blend ]]; then
                extra+=(INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=0 INK2_FUSED_LOOP_BLEND=1)
            else
                extra+=(INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=1 INK2_FUSED_LOOP_BLEND=1)
            fi
            ;;
        live-stock)
            src=$stage
            spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,7],[3,32,3]]}"
            ;;
        track1-final)
            src=$here/phase2-3
            [[ -d $src/plugin && -d $src/sparse ]]
            spec="{$base,\"num_speculative_tokens_per_batch_size\":[[1,2,6],[3,32,3]]}"
            extra=(INK2_DSPARK_EARLY_STOP=1 INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1 INK2_DRAFT_QUANT=w4 INK2_DRAFT_FUSED_NORM=1 INK2_DRAFT_FOLD_GEMV=1 INK2_VERIFY_ATTN_FA2=1 INK2_VERIFY_ATTN_VARIANT=1 INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=1 INK2_FUSED_LOOP_BLEND=1)
            ;;
        *) return 2 ;;
    esac

    if [[ -n ${EXTRA_ENV:-} ]]; then
        # shellcheck disable=SC2206
        extra+=( $EXTRA_ENV )
    fi

    mkdir -p "$dir"
    local driver=$runtime/driver-26.40
    local -a cmd=(env -u VLLM_API_KEY
        "PYTHONPATH=$src/plugin:$src/sparse:$runtime/serve" "TRITON_CACHE_DIR=$stage/triton"
        "LD_LIBRARY_PATH=$driver/usr/lib/x86_64-linux-gnu:$driver/usr/lib:$driver/usr/local/lib"
        "LIBRARY_PATH=$driver/usr/lib/x86_64-linux-gnu:$driver/usr/lib" "CPATH=$driver/usr/include"
        "OCL_ICD_VENDORS=$runtime/opencl-vendors" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
        NEOReadDebugKeys=1 ForcePreemptionMode=3 VLLM_LOGGING_LEVEL=INFO
        INK2_CUTLASS_MOE=1 INK2_HYBRID_PREFIX_SDPA=1 INK2_SPARSE_CONV_HISTORY=1 "${extra[@]}"
        "$py" -B -m vllm.entrypoints.cli.main serve "$weights"
        --host 127.0.0.1 --port 18080 --served-model-name inkling-2-mini
        --language-model-only --dtype bfloat16 --max-model-len "${MAXLEN:-409000}"
        --max-num-batched-tokens 2048 --gpu-memory-utilization 0.98 --max-num-seqs 32
        --block-size 64 --kv-cache-dtype fp8
        --enable-prompt-tokens-details --generation-config auto --chat-template "$weights/chat_template.jinja"
        --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling
        -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
        --speculative-config "$spec")
    if [[ ${NO_PREFIX_CACHE:-0} == 1 ]]; then
        cmd+=(--no-enable-prefix-caching)
    else
        cmd+=(--enable-prefix-caching)
    fi
    if ((use_no_async)); then
        cmd+=(--no-async-scheduling)
    fi
    if [[ $arm == profile-cpu-xpu ]]; then
        cmd+=(--profiler-config "$(printf '{"profiler":"torch","torch_profiler_dir":"%s","torch_profiler_activities":["CPU","XPU"],"torch_profiler_with_stack":false,"ignore_frontend":true}' "$dir/trace")")
    fi
    cmd+=("${extra_flags[@]}")

    printf '%q ' "${cmd[@]}" >"$dir/launch.txt"; printf '\n' >>"$dir/launch.txt"
    local t0=$SECONDS
    setsid "${cmd[@]}" >"$dir/server.log" 2>&1 9>&- &
    candidate_pid=$!
    for ((i=0; i<480; i++)); do
        kill -0 "$candidate_pid" 2>/dev/null || { tail -80 "$dir/server.log" >&2; return 1; }
        if curl -fsS --max-time 2 http://127.0.0.1:18080/health >/dev/null 2>&1; then
            echo "startup_s=$((SECONDS - t0))" >"$dir/startup.txt"
            curl -fsS --max-time 5 http://127.0.0.1:18080/v1/models >"$dir/models.json"
            grep -E 'Available KV cache memory|XPU KV cache size|KV cache size|async|Async|speculative' "$dir/server.log" | head -n 40 | tee "$dir/capacity.txt" || true
            return 0
        fi
        sleep 1
    done
    tail -80 "$dir/server.log" >&2
    return 1
}

bench() {  # 3 paired trials per concurrency; seeds depend only on (n, trial)
    local dir=$1; shift
    PYTHONPATH="$stage/sparse:$stage" HF_HUB_OFFLINE=1 "$py" -B - "$dir" "$weights" "$@" <<'PY'
import sys
from pathlib import Path
from sweep import bench

root = Path(sys.argv[1])
for arg in sys.argv[3:]:
    for trial in (1, 2, 3):
        row = bench(root, sys.argv[2], int(arg), trial, timeout_s=300)
        if not row["passed"]:
            raise RuntimeError(f"benchmark check failed: {row}")
PY
}

[[ $(id -un) == mike && $(hostname -s) == b70-dev ]]
systemctl is-active --quiet "$svc"
sudo -n true
[[ -x $py && -s $stage/sweep.py && -s $here/checks.py ]]
if curl -fsS --max-time 3 http://127.0.0.1:18080/health >/dev/null 2>&1; then
    echo 'Loopback candidate port is already serving' >&2; exit 1
fi
cp -p "$live" "$out/saved-launcher.sh"
"$py" -I -c 'import importlib.metadata as m; print("\n".join(sorted(f"{d.name}=={d.version}" for d in m.distributions())))' >"$out/environment.txt"
{ uname -a; cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap 2>/dev/null || true; git -C "$stage/sparse" rev-parse HEAD 2>/dev/null || true; } >"$out/host.txt"
if [[ ${COLLECT_ENV:-0} == 1 ]]; then
    PYTHONPATH="$stage/sparse:$stage/plugin" "$py" -B -m vllm.collect_env >"$out/collect_env.txt" 2>&1 || true
fi
curl -fsS --max-time 5 http://127.0.0.1:8080/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ { seen++; if ($NF != 0) busy=1 } END { exit(seen < 2 || busy) }'
restore=1
sudo -n systemctl stop "$svc"
if [[ -n ${PRETEST:-} ]]; then
    export PRETEST_DIR="$out"
    bash -c "$PRETEST" 2>&1 | tee "$out/pretest.log"
    if [[ $* == pretest-only ]]; then exit 0; fi
fi
ref= arm_idx=0 full_needle_done=0
for arm in "$@"; do
    arm_idx=$((arm_idx + 1))
    dir=$out/$(printf '%02d' "$arm_idx")-$arm
    boot "$arm" "$dir"
    if [[ $arm == profile-cpu-xpu ]]; then
        "$py" -B "$here/profile_cpu_xpu.py" "$dir" | tee "$dir/profile.log"
        stop_candidate
        continue
    fi
    if [[ ${NEEDLE_ONLY:-0} == 1 ]]; then
        "$py" -B "$here/checks.py" needle "$dir" --tokens 375000 | tee "$dir/needle.log" || echo "NEEDLE FAILED 375000" | tee -a "$dir/needle.log"
        stop_candidate
        continue
    fi
    if [[ ${DIAG_ONLY:-0} == 1 ]]; then
        "$py" -B "$here/checks.py" chat "$dir" --depth 30000 --cases 3 | tee "$dir/chat.log"
        grep -E "INK2_VERIFY_ATTN_DIAG" "$dir/server.log" | head -n 30 || true
        stop_candidate
        continue
    fi
    if [[ ${LONG_SWEEP_ONLY:-0} == 1 ]]; then
        "$py" -B "$here/serve_long_sweep.py" "$dir" | tee "$dir/long-sweep.log"
        stop_candidate
        continue
    fi
    "$py" -B "$here/checks.py" parity "$dir" ${ref:+--reference "$ref"} | tee "$dir/parity.log"
    [[ -n $ref ]] || ref=$dir
    "$py" -B "$here/checks.py" chat "$dir" | tee "$dir/chat.log"
    if [[ ${PLUS30K:-0} == 1 || ${QUICK:-0} != 1 ]]; then
        "$py" -B "$here/checks.py" chat "$dir" --depth 30000 --cases 3 | tee -a "$dir/chat.log"
    fi
    if [[ ${DEEP:-0} == 1 ]]; then
        "$py" -B "$here/serve-deep.py" "$dir" | tee "$dir/deep.log"
    fi
    if [[ ${COLD:-0} == 1 ]]; then
        "$py" -B "$here/serve-cold.py" "$dir" | tee "$dir/cold.log"
    fi
    if [[ ${C8_REPEATS:-0} -gt 0 ]]; then
        for t in $(seq 1 "$C8_REPEATS"); do
            mkdir -p "$dir/c8-r$t"
            "$py" -B "$here/checks.py" chatc "$dir/c8-r$t" --concurrency 8 | tee -a "$dir/chat.log"
        done
    fi
    if [[ ${COLD_ONLY:-0} == 1 ]]; then
        stop_candidate
        continue
    fi
    if [[ ${QUICK:-0} == 1 ]]; then
        if [[ ${PUB_BENCH:-0} == 1 ]]; then
            bench "$dir" 1 2 4 8 16 32 | tee "$dir/bench.log"
        else
            bench "$dir" 1 4 8 16 32 | tee "$dir/bench.log"
        fi
        for c in 8 32; do "$py" -B "$here/checks.py" chatc "$dir" --concurrency $c | tee -a "$dir/chat.log"; done
        if [[ ${CAND_NEEDLES:-0} == 1 && $arm != *-ctl && $arm != live-stock && $full_needle_done == 0 ]]; then
            "$py" -B "$here/checks.py" needle "$dir" --tokens 200000 | tee "$dir/needle.log" || echo "NEEDLE FAILED 200000" | tee -a "$dir/needle.log"
            "$py" -B "$here/checks.py" needle "$dir" --tokens 375000 | tee -a "$dir/needle.log" || echo "NEEDLE FAILED 375000" | tee -a "$dir/needle.log"
            full_needle_done=1
        fi
        stop_candidate
        continue
    fi
    bench "$dir" 1 4 8 16 32 | tee "$dir/bench.log"
    for c in 8 32; do "$py" -B "$here/checks.py" chatc "$dir" --concurrency $c | tee -a "$dir/chat.log"; done
    "$py" -B "$here/checks.py" needle "$dir" --tokens 200000 | tee "$dir/needle.log" || echo "NEEDLE FAILED 200000" | tee -a "$dir/needle.log"
    if [[ $arm != sched7 && $arm != early-ctl && $arm != async-ctl && $arm != paired-ctl && $arm != paired-stock && $full_needle_done == 0 ]]; then
        "$py" -B "$here/checks.py" needle "$dir" --tokens 375000 | tee -a "$dir/needle.log" || echo "NEEDLE FAILED 375000" | tee -a "$dir/needle.log"
        full_needle_done=1
    fi
    stop_candidate
done
echo "B70 development A/B finished: $out"
