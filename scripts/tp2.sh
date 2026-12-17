#!/usr/bin/env bash
# Serve ERNIE 5.5 Flash Preview at TP2 on two directly cabled DGX Sparks.
#   scripts/tp2.sh up [image] [extra serve args...]
#   scripts/tp2.sh down | logs [head|worker] | status | guard [steady|stop]
#
# Configure cluster nodes via environment variables or a gitignored .env.local file
# (see .env.local.example).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

REV="$(tr -d '[:space:]' < "$ROOT/overlay/VLLM_REV")"
DEFAULT_IMAGE="${IMAGE_NAME:-spark-ernie55}:${REV}"

HEAD="${HEAD:-spark-head}"
WORKER="${WORKER:-spark-worker}"
MASTER="${MASTER:-192.168.200.1}"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-8100}"
MODEL="${MODEL:-/models/ERNIE-5.5-Flash-Preview}"
CACHE_DIR="${CACHE_DIR:-\$HOME/.cache/spark-ernie55-jit}"
VLLM_DEV="${VLLM_DEV:-\$HOME/vllm-dev}"
NAME="${CONTAINER_NAME:-ernie-tp2}"
_DEFAULT_SPEC_CONFIG='{"method":"dspark","num_speculative_tokens":7,"enable_adaptive_verification":true,"rejection_sample_method":"block"}'
SPEC_CONFIG="${SPEC_CONFIG:-$_DEFAULT_SPEC_CONFIG}"
MEMGUARD_DIR="${MEMGUARD_DIR:-\$HOME/.local/libexec/spark-ernie55}"
MEMGUARD_ENABLE="${MEMGUARD_ENABLE:-1}"
MEMGUARD_STARTUP_GIB="${MEMGUARD_STARTUP_GIB:-4}"
MEMGUARD_STARTUP_INTERVAL="${MEMGUARD_STARTUP_INTERVAL:-0.25}"
MEMGUARD_STARTUP_WAIT="${MEMGUARD_STARTUP_WAIT:-120}"
MEMGUARD_STEADY_GIB="${MEMGUARD_STEADY_GIB:-3}"
MEMGUARD_STEADY_INTERVAL="${MEMGUARD_STEADY_INTERVAL:-2}"
MEMGUARD_WARN_GIB="${MEMGUARD_WARN_GIB:-0}"
WAIT_HEALTH_SECONDS="${WAIT_HEALTH_SECONDS:-420}"
DEFRAG_BEFORE_START="${DEFRAG_BEFORE_START:-1}"

env_args=(
  -e VLLM_USE_DEEP_GEMM=1
  -e MAX_JOBS=8
  -e MALLOC_ARENA_MAX=2
  -e MALLOC_MMAP_THRESHOLD_=131072
  -e MALLOC_TRIM_THRESHOLD_=131072
  -e VLLM_SCHEDULER_UNCAP_PREFILL_ONLY_STEPS=1
  -e PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85
  -e VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=67108864
  -e VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=sparse_mla_sm120_decode_dsv4
  -e VLLM_DS41_L2_PREFETCH_WO_BANDS=17-32=10,33-64=0
  -e VLLM_DS41_L2_PREFETCH_FFN_BANDS=33-64=0
  -e VLLM_DS41_L2_PREFETCH_NEXT_BANDS=33-64=0
  -e TILELANG_CACHE_DIR=/root/.cache/tilelang
  -e TRITON_CACHE_DIR=/root/.cache/triton
  -e CUDA_CACHE_PATH=/root/.cache/nv/ComputeCache
  -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0
  -e NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0 -e NCCL_IB_MERGE_NICS=1
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET
  -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_CROSS_NIC=1
  -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e GLOO_SOCKET_IFNAME=enp1s0f0np0 -e TP_SOCKET_IFNAME=enp1s0f0np0
  -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_NVLS_ENABLE=0 -e NCCL_MNNVL_ENABLE=0
  -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1
  -e VLLM_SHARE_PYNCCL_COMMS=1
  -e NCCL_PROTO=^LL128 -e NCCL_LL128_BUFFSIZE=262144 -e NCCL_BUFFSIZE=1048576 -e NCCL_MAX_NCHANNELS=8
  -e NCCL_DEBUG=WARN -e NCCL_DEBUG_SUBSYS=INIT
)
for kv in ${EXTRA_ENV:-}; do env_args+=(-e "$kv"); done
[ "${DEV_UNFREEZE:-0}" = "1" ] && env_args+=(-e VLLM_TILELANG_DEV_UNFREEZE=1)

run_args=(
  --network=host --ipc=host --gpus=all --device=/dev/infiniband:/dev/infiniband:rwm
  --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 --ulimit=stack=67108864:67108864 --shm-size=16g
  --security-opt=seccomp=unconfined --cpuset-cpus=5-19
  -v "$MODEL:/models/ernie:ro" -v "$CACHE_DIR:/root/.cache"
)
[ "${DEV_TREE:-0}" = "1" ] && run_args+=(-v "$VLLM_DEV:/opt/spark-ernie55/vllm:ro")
if [ -n "${KV_OFFLOAD_DIR:-}" ]; then
  run_args+=(-v "$KV_OFFLOAD_DIR:/kv-offload")
fi
for m in ${EXTRA_MOUNTS:-}; do run_args+=(-v "$m"); done

GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.89}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SCHEDULED_TOKENS="${MAX_NUM_SCHEDULED_TOKENS:-2048}"
ENABLE_FLASHINDEXER="${ENABLE_FLASHINDEXER:-1}"
FLASHINDEXER_MIN_KV_LEN="${FLASHINDEXER_MIN_KV_LEN:-262144}"
env_args+=(-e "SPARK_ERNIE_FLASHINDEXER_MIN_KV_LEN=${FLASHINDEXER_MIN_KV_LEN}")
serve=(
  /models/ernie --served-model-name ernie --host "$API_HOST" --port "$API_PORT" --trust-remote-code
  --tensor-parallel-size 2 --nnodes 2 --master-addr "$MASTER" --master-port 29501
  --load-format direct
  --moe-backend tilelang --kv-cache-dtype fp8 --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 8
  --max-num-batched-tokens 8448 --max-num-scheduled-tokens "$MAX_NUM_SCHEDULED_TOKENS" --gpu-memory-utilization "$GPU_MEM_UTIL"
  --prefill-yield short --prefill-yield-limit-s 10 --async-scheduling --mm-processor-cache-gb 0
  --compilation-config '{"max_cudagraph_capture_size": 64}'
  --kernel-config '{"linear_backend": "tilelang"}'
  --reasoning-parser ernie5 --tool-call-parser ernie5 --enable-auto-tool-choice
  --enable-prompt-tokens-details
)
if [ "$ENABLE_FLASHINDEXER" = "1" ]; then
  serve+=(--hf-overrides '{"enable_flashindexer": true}')
fi
if [ -n "${KV_OFFLOAD_DIR:-}" ]; then
  KV_OFFLOAD_NVME_BYTES="${KV_OFFLOAD_NVME_BYTES:-137438953472}"
  KV_OFFLOAD_STAGING_BYTES="${KV_OFFLOAD_STAGING_BYTES:-268435456}"
  KV_OFFLOAD_POLICY="${KV_OFFLOAD_POLICY:-arc}"
  KV_OFFLOAD_STORE_THRESHOLD="${KV_OFFLOAD_STORE_THRESHOLD:-2}"
  KV_OFFLOAD_MIN_TOKENS="${KV_OFFLOAD_MIN_TOKENS:-8192}"
  serve+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"NVMeOffloadingSpec\",\"spec_module_path\":\"vllm.models.ernie5_5.nvidia.nvme_offload\",\"nvme_dir\":\"/kv-offload\",\"nvme_bytes_to_use\":${KV_OFFLOAD_NVME_BYTES},\"staging_bytes\":${KV_OFFLOAD_STAGING_BYTES},\"n_io_threads\":16,\"eviction_policy\":\"${KV_OFFLOAD_POLICY}\",\"store_threshold\":${KV_OFFLOAD_STORE_THRESHOLD},\"min_offload_tokens\":${KV_OFFLOAD_MIN_TOKENS}}}")
fi
if [ "${NO_SPEC:-0}" != "1" ] && [ -n "$SPEC_CONFIG" ]; then
  serve+=(--speculative-config "$SPEC_CONFIG")
fi

q() { printf '%q ' "$@"; }

sync_memguard() {
  for node in "$HEAD" "$WORKER"; do
    tar -C "$ROOT/scripts" -cf - memguard.sh memguard-start.sh \
      | ssh "$node" "mkdir -p \"$MEMGUARD_DIR\" && tar -xf - -C \"$MEMGUARD_DIR\" && chmod 755 \"$MEMGUARD_DIR/memguard.sh\" \"$MEMGUARD_DIR/memguard-start.sh\""
  done
}

arm_memguard() {
  local node="$1" phase="$2" mode="$3"
  local gib interval wait_s warn_gib=0
  if [ "$phase" = "startup" ]; then
    gib="$MEMGUARD_STARTUP_GIB"
    interval="$MEMGUARD_STARTUP_INTERVAL"
    wait_s="$MEMGUARD_STARTUP_WAIT"
  else
    gib="$MEMGUARD_STEADY_GIB"
    interval="$MEMGUARD_STEADY_INTERVAL"
    wait_s="0"
    warn_gib="$MEMGUARD_WARN_GIB"
  fi
  ssh "$node" "\"$MEMGUARD_DIR/memguard-start.sh\" $(printf '%q ' "$NAME" "$phase" "$gib" "$interval" "$wait_s" "$mode" "$warn_gib")"
}

stop_memguard() {
  local node="$1"
  ssh "$node" "sudo -n systemctl stop ${NAME}-memguard.service >/dev/null 2>&1 || true; sudo -n systemctl reset-failed ${NAME}-memguard.service >/dev/null 2>&1 || true"
}

wait_for_health() {
  local deadline=$((SECONDS + WAIT_HEALTH_SECONDS))
  local tick=0
  while ((SECONDS < deadline)); do
    if curl -s -m 2 -f -o /dev/null "http://${API_HOST}:${API_PORT}/health"; then
      echo "API healthy at http://${API_HOST}:${API_PORT}/health"
      return 0
    fi
    if ((tick % 5 == 0)); then
      for node in "$HEAD" "$WORKER"; do
        local running
        running="$(ssh "$node" "docker inspect --format '{{.State.Running}}' $NAME 2>/dev/null || true")"
        if [ "$running" != "true" ]; then
          echo "$node: container $NAME stopped before becoming healthy" >&2
          for n in "$HEAD" "$WORKER"; do stop_memguard "$n"; done
          ssh "$node" "docker logs --tail 40 $NAME 2>&1 | grep -v VLLM_API_KEY || true" >&2
          ssh "$node" "journalctl -t spark-memguard -n 10 --no-pager 2>/dev/null || true" >&2
          return 1
        fi
      done
    fi
    tick=$((tick + 1))
    sleep 2
  done
  echo "Timed out after ${WAIT_HEALTH_SECONDS}s waiting for API health" >&2
  return 1
}

case "${1:-}" in
  up)
    shift
    if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
      image="$1"
      shift
    else
      image="$DEFAULT_IMAGE"
    fi
    for node in "$HEAD" "$WORKER"; do
      ssh "$node" "docker image inspect $image >/dev/null && test -f $MODEL/config.json" \
        || { echo "$node: missing $image or $MODEL" >&2; exit 1; }
      mem_total_kb="$(ssh "$node" "awk '/^MemTotal:/ {print \$2}' /proc/meminfo")"
      if [ -n "$mem_total_kb" ] && [ "$mem_total_kb" -lt 128000000 ]; then
        mem_gib="$(awk -v kb="$mem_total_kb" 'BEGIN {printf "%.1f", kb / 1048576}')"
        echo "WARNING: $node MemTotal is ${mem_gib} GiB (< 122 GiB). Set UEFI Display Reserved Memory to 0.5 GB (Advanced -> Advanced Menu -> Platform Configuration) for GPU_MEM_UTIL=${GPU_MEM_UTIL}, or lower GPU_MEM_UTIL to 0.85-0.86." >&2
      fi
    done
    for node in "$WORKER" "$HEAD"; do
      stop_memguard "$node"
      ssh "$node" "docker rm -f $NAME >/dev/null 2>&1 || true"
      ssh "$node" 'for f in /dev/shm/psm_* /dev/shm/sem.mp-*; do [ -e "$f" ] || continue; fuser "$f" >/dev/null 2>&1 || rm -f "$f" 2>/dev/null || true; done'
      if [ "$DEFRAG_BEFORE_START" = "1" ]; then
        ssh "$node" "sudo -n sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null && echo 1 | sudo -n tee /proc/sys/vm/compact_memory >/dev/null"
      fi
    done
    if [ "$MEMGUARD_ENABLE" = "1" ]; then
      sync_memguard
      arm_memguard "$WORKER" startup prelaunch
      arm_memguard "$HEAD" startup prelaunch
    fi
    head_host_ip="${HEAD_HOST_IP:-$MASTER}"
    worker_host_ip="${WORKER_HOST_IP:-${WORKER_SYNC_IP:-}}"
    if [ -z "$worker_host_ip" ]; then
      worker_host_ip="$(ssh "$WORKER" "ip -4 route get $(printf '%q' "$MASTER") 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"src\"){print \$(i+1); exit}}'")"
    fi
    worker_env_args=("${env_args[@]}")
    [ -n "$worker_host_ip" ] && worker_env_args+=(-e "VLLM_HOST_IP=$worker_host_ip")
    head_env_args=("${env_args[@]}" -e "VLLM_HOST_IP=$head_host_ip")
    ssh "$WORKER" "docker run -d --name $NAME $(q "${run_args[@]}" "${worker_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 1 --headless)"
    ssh "$HEAD" "docker run -d --name $NAME $(q "${run_args[@]}" "${head_env_args[@]}" "$image" "${serve[@]}" "$@" --node-rank 0)"
    if [ "${NO_WAIT:-0}" != "1" ] && [ "$MEMGUARD_ENABLE" = "1" ]; then
      wait_for_health
      arm_memguard "$HEAD" steady running
      arm_memguard "$WORKER" steady running
    fi
    ;;
  down)
    for node in "$HEAD" "$WORKER"; do
      stop_memguard "$node"
      ssh "$node" "docker rm -f $NAME" || true
    done
    ;;
  guard)
    action="${2:-steady}"
    case "$action" in
      steady)
        sync_memguard
        for node in "$HEAD" "$WORKER"; do arm_memguard "$node" steady running; done
        ;;
      stop)
        for node in "$HEAD" "$WORKER"; do stop_memguard "$node"; done
        ;;
      *)
        echo "usage: $0 guard [steady|stop]" >&2; exit 2 ;;
    esac
    ;;
  logs)
    node="$HEAD"; [ "${2:-head}" = worker ] && node="$WORKER"
    ssh "$node" "docker logs --tail ${TAIL:-60} $NAME 2>&1 | grep -v VLLM_API_KEY"
    ;;
  status)
    for node in "$HEAD" "$WORKER"; do
      mg="$(ssh "$node" "sudo -n systemctl is-active ${NAME}-memguard.service 2>/dev/null || true")"
      [ -n "$mg" ] || mg="inactive"
      echo "$node: $(ssh "$node" "docker ps --filter name=$NAME --format '{{.Status}}'") $(ssh "$node" "grep -E '^MemAvailable' /proc/meminfo") memguard=$mg"
    done
    curl -s -m 3 -o /dev/null -w "health %{http_code}\n" "http://${API_HOST}:${API_PORT}/health" || true
    ;;
  *)
    sed -n '2,6p' "$0"; exit 2 ;;
esac
