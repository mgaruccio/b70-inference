#!/usr/bin/env bash
# Run on b70-dev, from the scratch directory. Usage: ./run-b70.sh stock mx4 stock
# All arms use the same staged plugin; only an explicit expert overlay differs.
set -Eeuo pipefail
[[ $# -gt 0 ]]
base=$(cd -- "$(dirname -- "$0")" && pwd)
p=$HOME/inkling-vllm-xpu
live=$p/c1-track1-20261128
v=$p/sparse-69444/.venv
rt=$HOME/flint-vllm-spike
d=$rt/driver-26.40
weights=$p/weights-ed40e7da625f594fc9c4990f5f66be24873c22d7
compiler=/opt/intel/oneapi/compiler/latest
export PATH="$compiler/bin:$v/bin:$PATH"
export PYTHONPATH="${INKLING_BENCH_PLUGIN:-$base/plugin}:$live/sparse:$base/upstream"
export LD_LIBRARY_PATH="$d/usr/lib/x86_64-linux-gnu:$d/usr/lib:$d/usr/local/lib:$v/lib"
export LIBRARY_PATH="$v/lib:$d/usr/lib/x86_64-linux-gnu:$d/usr/lib" CPATH="$d/usr/include:$compiler/include"
export CXX="$compiler/bin/icpx" MAX_JOBS=2
export HF_INT4_G16_BACKEND=${HF_INT4_G16_BACKEND:-native}
export OCL_ICD_VENDORS=$rt/opencl-vendors
export INK2_CUTLASS_MOE=1 INK2_HYBRID_PREFIX_SDPA=1 INK2_SPARSE_CONV_HISTORY=1
export INK2_FUSED_PREFIX_MERGE=1 INK2_FUSED_PREFIX_KV_GATHER=1 INK2_PREFILL_SYCL_SORT=1 INK2_VEC_SWIGLU=1
export INK2_SYCL_ROUTER_SORT=1 INK2_FUSED_CONV_MIX=1 INK2_FUSED_LOOP_BLEND=1
export TRITON_CACHE_DIR=$base/triton HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export NEOReadDebugKeys=1 ForcePreemptionMode=3 VLLM_LOGGING_LEVEL=INFO
unset VLLM_API_KEY OPENAI_API_KEY INK2_HF_INT4_G16_DIR INK2_G16_XMX_MIN_TOKENS
py=$v/bin/python
unit=inkling-inference.service
port=${BENCH_PORT:-18090}
url=http://127.0.0.1:$port
args=(-B -m vllm.entrypoints.cli.main)
run=$(mktemp -d "$base/run-$(date +%Y%m%d-%H%M%S).XXXXXX")
echo "run=$run"
exec 9>"$base/gpu.lock"
flock -n 9
for arm; do
    case "$arm" in
        stock) ;;
        mx4|all24) test -s "$base/$arm/layer-23.safetensors" ;;
        all24-xmx)
            test -s "$base/all24/layer-23.safetensors"
            [[ ${BENCH_XMX_MIN_TOKENS:-64} =~ ^[1-9][0-9]*$ ]]
            ;;
        *) echo "unknown arm $arm" >&2; exit 2 ;;
    esac
done
sha256sum "$p/serve/serve-inkling.sh" > "$run/production-launch.sha256"
{ date --iso-8601=seconds; uname -a; lscpu; lspci -nn; free -h; cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap; } > "$run/host.txt"
"$py" -B -c 'from importlib.metadata import version; print(*(version(p) for p in ("torch", "triton", "vllm")))' > "$run/versions.txt"
srv= restore=0
stop_scratch() {
    if [[ -n $srv ]]; then
        kill -TERM -- "-$srv" 2>/dev/null || :
        # Bound graceful shutdown so a stuck scratch server cannot block restoration.
        timeout 20 bash -c 'while kill -0 "$1" 2>/dev/null; do sleep 0.2; done' _ "$srv" || :
        kill -KILL -- "-$srv" 2>/dev/null || :
        wait "$srv" 2>/dev/null || :
        srv=
    fi
}
cleanup() {
    rc=$?
    trap - EXIT INT TERM HUP
    stop_scratch
    if (( restore )); then
        sudo -n systemctl start "$unit" || rc=1
        if timeout 240 bash -c 'until curl -fsS -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1; do sleep 2; done'; then
            echo 'production /health ready' | tee "$run/restoration.txt"
        else
            systemctl status "$unit" --no-pager -n 8 >> "$run/restoration.txt" || :
            rc=1
        fi
        sha256sum --check "$run/production-launch.sha256" >> "$run/restoration.txt" || rc=1
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if systemctl is-active --quiet "$unit"; then
    restore=1
    sudo -n systemctl stop "$unit"
fi
common=(serve "$weights" --host 127.0.0.1 --port "$port" --served-model-name inkling-g16-ab
        --language-model-only --dtype bfloat16 --max-model-len "${BENCH_MAXLEN:-32768}"
        --max-num-batched-tokens 2048 --gpu-memory-utilization 0.94 --max-num-seqs 32
        --block-size 64 --no-enable-prefix-caching --no-async-scheduling --kv-cache-dtype fp8
        --generation-config vllm --chat-template "$weights/chat_template.jinja" --reasoning-parser inkling
        -cc.mode=none "-cc.cudagraph_mode=${BENCH_GRAPH_MODE:-FULL_DECODE_ONLY}")
idx=0
for arm; do
    idx=$((idx + 1))
    dir=$(printf '%s/%02d-%s' "$run" "$idx" "$arm")
    mkdir "$dir"
    unset INK2_HF_INT4_G16_DIR INK2_G16_XMX_MIN_TOKENS
    case "$arm" in
        mx4|all24) export INK2_HF_INT4_G16_DIR="$base/$arm" ;;
        all24-xmx)
            export INK2_HF_INT4_G16_DIR="$base/all24"
            export INK2_G16_XMX_MIN_TOKENS=${BENCH_XMX_MIN_TOKENS:-64}
            ;;
    esac
    env | sort | grep -E '^(INK2_|HF_INT4_G16_|PYTHONPATH=|.*LIBRARY_PATH=|CXX=|TRITON_|VLLM_|OCL_|NEO|ForcePreemption)' > "$dir/env.txt"
    printf '%q ' "$py" "${args[@]}" "${common[@]}" > "$dir/launch.txt"; printf '\n' >> "$dir/launch.txt"
    echo "arm $idx $arm"
    setsid "$py" "${args[@]}" "${common[@]}" > "$dir/server.log" 2>&1 & srv=$!
    deadline=$((SECONDS + 380))
    until curl -fsS -m 2 "$url/health" >/dev/null 2>&1; do
        if ! kill -0 "$srv" 2>/dev/null || (( SECONDS > deadline )); then tail -60 "$dir/server.log"; exit 1; fi
        sleep 2
    done
    mapfile -t loaded < <(sed -nE 's/.*Loaded Inkling2 HF-INT4-G16 experts layer ([0-9]+) .*/\1/p' "$dir/server.log" | sort -nu)
    want=()
    case "$arm" in
        mx4) mapfile -t want < <(seq 20 23) ;;
        all24|all24-xmx) mapfile -t want < <(seq 0 23) ;;
    esac
    if [[ "${loaded[*]}" != "${want[*]}" ]]; then
        printf 'G16 layers loaded: [%s], expected [%s]\n' "${loaded[*]}" "${want[*]}" >&2; exit 1
    fi
    if (( ${#want[@]} )); then echo "verified G16 layers: ${loaded[*]}"; fi
    if [[ $arm == all24-xmx ]]; then
        mapfile -t xmx_loaded < <(sed -nE "s/.*Loaded Inkling2 HF-INT4-G16 experts layer ([0-9]+) .*xmx_min_tokens=${INK2_G16_XMX_MIN_TOKENS}\\):.*/\\1/p" "$dir/server.log" | sort -nu)
        [[ "${xmx_loaded[*]}" == "${want[*]}" ]] || { echo 'XMX threshold not confirmed on every bank' >&2; exit 1; }
        echo "verified XMX threshold: $INK2_G16_XMX_MIN_TOKENS"
    fi
    curl -fsS -m 180 "$url/v1/completions" -H 'Content-Type: application/json' \
         -d '{"model":"inkling-g16-ab","prompt":"A pound of feathers and a pound of lead weigh","max_tokens":16,"temperature":0,"ignore_eos":true,"logprobs":1,"return_token_ids":true}' > "$dir/smoke.json"
    jq -e '(.usage.completion_tokens == 16) and ((.choices[0].token_ids | length) == 16) and ((.choices[0].logprobs.token_logprobs | length) == 16)' "$dir/smoke.json" >/dev/null
    curl -fsS "$url/metrics" > "$dir/metrics-before.txt"
    if [[ ${SMOKE_ONLY:-0} = 0 ]]; then
        for c in 1 2 4 8; do
            for trial in 1 2 3; do
                bench=(bench serve --backend vllm --base-url "$url" --endpoint /v1/completions
                       --model inkling-g16-ab --tokenizer "$weights" --dataset-name random
                       --random-input-len 512 --random-output-len 128 --max-concurrency "$c"
                       --num-prompts "$((8 + 2 * c))" --seed "$((615 + trial))" --temperature 0
                       --ignore-eos --save-result --save-detailed --result-dir "$dir" --result-filename "vllm-c$c-$trial.json")
                printf '%q ' "$py" "${args[@]}" "${bench[@]}" >> "$dir/commands.txt"; printf '\n' >> "$dir/commands.txt"
                "$py" "${args[@]}" "${bench[@]}" > "$dir/vllm-c$c-$trial.log" 2>&1 || { tail -60 "$dir/vllm-c$c-$trial.log"; exit 1; }
            done
        done
        if [[ ${SKIP_QUALITY:-0} = 0 ]]; then
            quality=("$base/bench_quality.py" run "$url" "$base/gsm8k-test.jsonl" "$dir/quality.json" --gsm8k-size "${GSM8K_SIZE:-24}")
            printf '%q ' "$py" "${quality[@]}" >> "$dir/commands.txt"; printf '\n' >> "$dir/commands.txt"
            "$py" "${quality[@]}" | tee "$dir/quality.log"
        fi
        if [[ ${QUICK_CONTEXT:-0} = 1 ]]; then
            "$py" "$base/cold.py" "$url" "$dir/cold.jsonl" "${BENCH_MAXLEN:-32768}"
        fi
    fi
    curl -fsS "$url/metrics" > "$dir/metrics-after.txt"
    stop_scratch
    echo "arm $idx $arm complete"
done
