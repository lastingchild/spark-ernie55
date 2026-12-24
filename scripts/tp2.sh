#!/usr/bin/env bash
# Serve ERNIE 5.5 Flash Preview at TP2 on two directly cabled DGX Sparks.
#   scripts/tp2.sh up [image] [extra serve args...]
#   PROFILE=fast scripts/tp2.sh up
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
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-ERNIE-5.5-Flash-Preview}"
LEGACY_ERNIE_ALIAS="${LEGACY_ERNIE_ALIAS:-0}"
WEIGHTLESS_STEER_PATH="${WEIGHTLESS_STEER_PATH:-}"
WEIGHTLESS_STEER_MODEL="${WEIGHTLESS_STEER_MODEL:-ERNIE-5.5-Flash-Preview-weightless}"
WEIGHTLESS_STEER_ALPHA="${WEIGHTLESS_STEER_ALPHA:-}"
if [ -z "${WEIGHTLESS_STEER_GENERATION_DEFAULTS+x}" ]; then
  WEIGHTLESS_STEER_GENERATION_DEFAULTS='{"temperature":0.6,"top_p":0.95}'
fi
MODEL="${MODEL:-/models/ERNIE-5.5-Flash-Preview}"
CACHE_DIR="${CACHE_DIR:-\$HOME/.cache/spark-ernie55-jit}"
VLLM_DEV="${VLLM_DEV:-\$HOME/vllm-dev}"
NAME="${CONTAINER_NAME:-ernie-tp2}"
PROFILE="${PROFILE:-lossless}"
case "${PROFILE,,}" in
  lossless|default|strict)
    SPARK_ERNIE_BATCH_INVARIANT_VERIFY="${SPARK_ERNIE_BATCH_INVARIANT_VERIFY:-1}"
    SPARK_ERNIE_INVARIANT_PREFILL_DENSE="${SPARK_ERNIE_INVARIANT_PREFILL_DENSE:-1}"
    SPARK_ERNIE_INVARIANT_PREFILL_MISC="${SPARK_ERNIE_INVARIANT_PREFILL_MISC:-1}"
    ;;
  fast)
    SPARK_ERNIE_BATCH_INVARIANT_VERIFY="${SPARK_ERNIE_BATCH_INVARIANT_VERIFY:-0}"
    SPARK_ERNIE_INVARIANT_PREFILL_DENSE="${SPARK_ERNIE_INVARIANT_PREFILL_DENSE:-0}"
    SPARK_ERNIE_INVARIANT_PREFILL_MISC="${SPARK_ERNIE_INVARIANT_PREFILL_MISC:-0}"
    ;;
  *)
    echo "ERROR: unknown PROFILE='${PROFILE}' (expected 'lossless' or 'fast')" >&2
    exit 2
    ;;
esac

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
WAIT_HEALTH_SECONDS="${WAIT_HEALTH_SECONDS:-480}"
DEFRAG_BEFORE_START="${DEFRAG_BEFORE_START:-1}"

# SparkNet v0.9.4 Zero-SM DirectMesh + RoCE-only defaults (set VLLM_DISABLE_PYNCCL=0 to revert to PyNCCL)
VLLM_DISABLE_PYNCCL="${VLLM_DISABLE_PYNCCL:-1}"
VLLM_ROCE_ALLREDUCE="${VLLM_ROCE_ALLREDUCE:-1}"
SPARKNET_ROCE_HCA="${SPARKNET_ROCE_HCA:-${SPARKNET_ROCE_HCAS:-rocep1s0f0,roceP2p1s0f0}}"
SPARKNET_ROCE_SUBNETS="${SPARKNET_ROCE_SUBNETS:-}"
SPARKNET_ROCE_TOPOLOGY="${SPARKNET_ROCE_TOPOLOGY:-direct}"
SPARKNET_ROCE_PROXY_CPU="${SPARKNET_ROCE_PROXY_CPU:-fast}"
SPARKNET_ROCE_MESH_WORKER_CPU="${SPARKNET_ROCE_MESH_WORKER_CPU:-fast}"
SPARKNET_ROCE_DIRECT_MESH_MB="${SPARKNET_ROCE_DIRECT_MESH_MB:-896}"
SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES="${SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES:-4194304}"
SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES="${SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES:-2097152}"
SPARKNET_ROCE_ALLGATHER_MAX_BYTES="${SPARKNET_ROCE_ALLGATHER_MAX_BYTES:-4194304}"
SPARKNET_ROCE_MAX_COLLECTIVE_BYTES="${SPARKNET_ROCE_MAX_COLLECTIVE_BYTES:-33554432}"
SPARKNET_ROCE_HOST_WAKE="${SPARKNET_ROCE_HOST_WAKE:-0}"
SPARKNET_ROCE_IDLE_SPIN_MS="${SPARKNET_ROCE_IDLE_SPIN_MS:-25}"
SPARKNET_ROCE_PREFILL_POLL_BUSY="${SPARKNET_ROCE_PREFILL_POLL_BUSY:-1}"
SPARKNET_ROCE_TIMEOUT_MS="${SPARKNET_ROCE_TIMEOUT_MS:-60000}"
# Default 0: C=4/8 decode packed-pair & VHA AllReduces (>512 KiB) otherwise
# hit 3-kernel Multi-CTA SOLO stalls; 1-kernel oneshot_allreduce wins 12/12
# DecodeBench cells with 0.000000 max_dlp (2026-12-23 Target 3 A/B).
SPARKNET_MULTI_CTA="${SPARKNET_MULTI_CTA:-0}"
SPARKNET_MULTI_CTA_MIN_BYTES="${SPARKNET_MULTI_CTA_MIN_BYTES:-1048577}"
SPARKNET_MULTI_CTA_GRID="${SPARKNET_MULTI_CTA_GRID:-16}"
SPARK_ERNIE_PACK_MOE_GATE="${SPARK_ERNIE_PACK_MOE_GATE:-1}"
SPARK_ERNIE_SM121_OPS="${SPARK_ERNIE_SM121_OPS:-1}"
SPARK_ERNIE_R0_PRE_WOA_GROUPS="${SPARK_ERNIE_R0_PRE_WOA_GROUPS:-auto}"
SPARK_ERNIE_R0_PRE_SMQ="${SPARK_ERNIE_R0_PRE_SMQ:-auto}"
SPARK_ERNIE_SM121_VHA_QUANT="${SPARK_ERNIE_SM121_VHA_QUANT:-0}"
SPARK_ERNIE_SM121_SIGMOID_QUANT="${SPARK_ERNIE_SM121_SIGMOID_QUANT:-0}"
SPARK_ERNIE_SM121_UNPACK_SLOT="${SPARK_ERNIE_SM121_UNPACK_SLOT:-0}"
SPARK_ERNIE_DSA_SM121_EXTEND="${SPARK_ERNIE_DSA_SM121_EXTEND:-0}"
SPARK_ERNIE_DSA_VHA_2SLICE="${SPARK_ERNIE_DSA_VHA_2SLICE:-0}"
SPARK_ERNIE_PACKED_FP4_MOE="${SPARK_ERNIE_PACKED_FP4_MOE:-1}"
SPARK_ERNIE_MOE_L2_TICKET="${SPARK_ERNIE_MOE_L2_TICKET:-1}"
SPARK_ERNIE_MOE_PREFILL_BLOCK_M="${SPARK_ERNIE_MOE_PREFILL_BLOCK_M:-96}"
SPARK_ERNIE_HCA_SP_FULL_HEADS="${SPARK_ERNIE_HCA_SP_FULL_HEADS:-1}"
SPARK_ERNIE_MOE_SP_LOCAL_FC1="${SPARK_ERNIE_MOE_SP_LOCAL_FC1:-1}"
SPARK_ERNIE_PF_DISCARD_MAX_BYTES="${SPARK_ERNIE_PF_DISCARD_MAX_BYTES:-25165824}"
SPARK_ERNIE_MHC_TILE_ROWS="${SPARK_ERNIE_MHC_TILE_ROWS:-384}"
SPARK_ERNIE_MHC_COOP_GRID="${SPARK_ERNIE_MHC_COOP_GRID:-0}"
SPARK_ERNIE_MHC_PDL="${SPARK_ERNIE_MHC_PDL:-1}"
SPARK_ERNIE_HCA_O_STRIP_ROWS="${SPARK_ERNIE_HCA_O_STRIP_ROWS:-192}"
SPARK_ERNIE_HCA_SPLIT_Z_HALF="${SPARK_ERNIE_HCA_SPLIT_Z_HALF:-1}"
SPARK_ERNIE_MOE_W2_GROUP_SB="${SPARK_ERNIE_MOE_W2_GROUP_SB:-auto}"
SPARK_ERNIE_MOE_W2_G4_MAX_ROWS="${SPARK_ERNIE_MOE_W2_G4_MAX_ROWS:-0}"
SPARK_ERNIE_MOE_W2_G2_MAX_ROWS="${SPARK_ERNIE_MOE_W2_G2_MAX_ROWS:-9216}"
SPARK_ERNIE_MOE_DIRECT_RS_SLOT="${SPARK_ERNIE_MOE_DIRECT_RS_SLOT:-1}"
SPARK_ERNIE_MOE_W2_WINDOW_RS="${SPARK_ERNIE_MOE_W2_WINDOW_RS:-1}"

env_args=(
  -e VLLM_USE_DEEP_GEMM=1
  -e "SPARK_ERNIE_BATCH_INVARIANT_VERIFY=${SPARK_ERNIE_BATCH_INVARIANT_VERIFY}"
  -e "SPARK_ERNIE_INVARIANT_PREFILL_DENSE=${SPARK_ERNIE_INVARIANT_PREFILL_DENSE}"
  -e "SPARK_ERNIE_INVARIANT_PREFILL_MISC=${SPARK_ERNIE_INVARIANT_PREFILL_MISC}"
  -e "SPARK_ERNIE_PACK_MOE_GATE=${SPARK_ERNIE_PACK_MOE_GATE}"
  -e "SPARK_ERNIE_SM121_OPS=${SPARK_ERNIE_SM121_OPS}"
  -e "SPARK_ERNIE_R0_PRE_WOA_GROUPS=${SPARK_ERNIE_R0_PRE_WOA_GROUPS}"
  -e "SPARK_ERNIE_R0_PRE_SMQ=${SPARK_ERNIE_R0_PRE_SMQ}"
  -e "SPARK_ERNIE_SM121_VHA_QUANT=${SPARK_ERNIE_SM121_VHA_QUANT}"
  -e "SPARK_ERNIE_SM121_SIGMOID_QUANT=${SPARK_ERNIE_SM121_SIGMOID_QUANT}"
  -e "SPARK_ERNIE_SM121_UNPACK_SLOT=${SPARK_ERNIE_SM121_UNPACK_SLOT}"
  -e "SPARK_ERNIE_DSA_SM121_EXTEND=${SPARK_ERNIE_DSA_SM121_EXTEND}"
  -e "SPARK_ERNIE_DSA_VHA_2SLICE=${SPARK_ERNIE_DSA_VHA_2SLICE}"
  -e "SPARK_ERNIE_PACKED_FP4_MOE=${SPARK_ERNIE_PACKED_FP4_MOE}"
  -e "SPARK_ERNIE_MOE_L2_TICKET=${SPARK_ERNIE_MOE_L2_TICKET}"
  -e "SPARK_ERNIE_MOE_PREFILL_BLOCK_M=${SPARK_ERNIE_MOE_PREFILL_BLOCK_M}"
  -e "SPARK_ERNIE_HCA_SP_FULL_HEADS=${SPARK_ERNIE_HCA_SP_FULL_HEADS}"
  -e "SPARK_ERNIE_MOE_SP_LOCAL_FC1=${SPARK_ERNIE_MOE_SP_LOCAL_FC1}"
  -e "SPARK_ERNIE_PF_DISCARD_MAX_BYTES=${SPARK_ERNIE_PF_DISCARD_MAX_BYTES}"
  -e "SPARK_ERNIE_MHC_TILE_ROWS=${SPARK_ERNIE_MHC_TILE_ROWS}"
  -e "SPARK_ERNIE_MHC_COOP_GRID=${SPARK_ERNIE_MHC_COOP_GRID}"
  -e "SPARK_ERNIE_MHC_PDL=${SPARK_ERNIE_MHC_PDL}"
  -e "SPARK_ERNIE_HCA_O_STRIP_ROWS=${SPARK_ERNIE_HCA_O_STRIP_ROWS}"
  -e "SPARK_ERNIE_HCA_SPLIT_Z_HALF=${SPARK_ERNIE_HCA_SPLIT_Z_HALF}"
  -e "SPARK_ERNIE_MOE_W2_GROUP_SB=${SPARK_ERNIE_MOE_W2_GROUP_SB}"
  -e "SPARK_ERNIE_MOE_W2_G4_MAX_ROWS=${SPARK_ERNIE_MOE_W2_G4_MAX_ROWS}"
  -e "SPARK_ERNIE_MOE_W2_G2_MAX_ROWS=${SPARK_ERNIE_MOE_W2_G2_MAX_ROWS}"
  -e "SPARK_ERNIE_MOE_DIRECT_RS_SLOT=${SPARK_ERNIE_MOE_DIRECT_RS_SLOT}"
  -e "SPARK_ERNIE_MOE_W2_WINDOW_RS=${SPARK_ERNIE_MOE_W2_WINDOW_RS}"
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
  -e "VLLM_DISABLE_PYNCCL=${VLLM_DISABLE_PYNCCL}"
  -e "VLLM_ROCE_ALLREDUCE=${VLLM_ROCE_ALLREDUCE}"
  -e "SPARKNET_ROCE_HCA=${SPARKNET_ROCE_HCA}"
  -e "SPARKNET_ROCE_TOPOLOGY=${SPARKNET_ROCE_TOPOLOGY}"
  -e "SPARKNET_ROCE_PROXY_CPU=${SPARKNET_ROCE_PROXY_CPU}"
  -e "SPARKNET_ROCE_MESH_WORKER_CPU=${SPARKNET_ROCE_MESH_WORKER_CPU}"
  -e "SPARKNET_ROCE_DIRECT_MESH_MB=${SPARKNET_ROCE_DIRECT_MESH_MB}"
  -e "SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES=${SPARKNET_ROCE_ALLREDUCE_CAPACITY_BYTES}"
  -e "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=${SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES}"
  -e "SPARKNET_ROCE_ALLGATHER_MAX_BYTES=${SPARKNET_ROCE_ALLGATHER_MAX_BYTES}"
  -e "SPARKNET_ROCE_MAX_COLLECTIVE_BYTES=${SPARKNET_ROCE_MAX_COLLECTIVE_BYTES}"
  -e "SPARKNET_ROCE_HOST_WAKE=${SPARKNET_ROCE_HOST_WAKE}"
  -e "SPARKNET_ROCE_IDLE_SPIN_MS=${SPARKNET_ROCE_IDLE_SPIN_MS}"
  -e "SPARKNET_ROCE_PREFILL_POLL_BUSY=${SPARKNET_ROCE_PREFILL_POLL_BUSY}"
  -e "SPARKNET_ROCE_TIMEOUT_MS=${SPARKNET_ROCE_TIMEOUT_MS}"
  -e "SPARKNET_MULTI_CTA=${SPARKNET_MULTI_CTA}"
  -e "SPARKNET_MULTI_CTA_MIN_BYTES=${SPARKNET_MULTI_CTA_MIN_BYTES}"
  -e "SPARKNET_MULTI_CTA_GRID=${SPARKNET_MULTI_CTA_GRID}"
  -e NCCL_NET=IB -e NCCL_NET_PLUGIN=none -e NCCL_IB_DISABLE=0
  -e NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0 -e NCCL_IB_MERGE_NICS=1
  -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_ROCE_VERSION_NUM=2 -e NCCL_IB_ADDR_FAMILY=AF_INET
  -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_SUBNET_PREFIX_LEN=24 -e NCCL_CROSS_NIC=1
  -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e GLOO_SOCKET_IFNAME=enp1s0f0np0 -e TP_SOCKET_IFNAME=enp1s0f0np0
  -e NCCL_P2P_DISABLE=1 -e NCCL_SHM_DISABLE=1 -e NCCL_NVLS_ENABLE=0 -e NCCL_MNNVL_ENABLE=0
  -e NCCL_CUMEM_ENABLE=1 -e NCCL_CUMEM_HOST_ENABLE=0 -e NCCL_IGNORE_CPU_AFFINITY=1
  -e VLLM_SHARE_PYNCCL_COMMS=1
  -e "NCCL_PROTO=${NCCL_PROTO:-^LL128}" -e "NCCL_LL128_BUFFSIZE=${NCCL_LL128_BUFFSIZE:-262144}" -e "NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-4194304}" -e "NCCL_MAX_NCHANNELS=${NCCL_MAX_NCHANNELS:-8}"
  -e NCCL_DEBUG=WARN -e NCCL_DEBUG_SUBSYS=INIT
)
for kv in ${EXTRA_ENV:-}; do env_args+=(-e "$kv"); done
[ -n "${SPARKNET_ROCE_SUBNETS:-}" ] && env_args+=(-e "SPARKNET_ROCE_SUBNETS=${SPARKNET_ROCE_SUBNETS}")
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
if [ -n "${WEIGHTLESS_STEER_PATH:-}" ]; then
  run_args+=(-v "$WEIGHTLESS_STEER_PATH:/models/ernie-glp.gguf:ro")
  env_args+=(
    -e "WEIGHTLESS_STEER_PATH=/models/ernie-glp.gguf"
    -e "WEIGHTLESS_STEER_MODEL=${WEIGHTLESS_STEER_MODEL}"
  )
  [ -n "${WEIGHTLESS_STEER_ALPHA:-}" ] && env_args+=(-e "WEIGHTLESS_STEER_ALPHA=${WEIGHTLESS_STEER_ALPHA}")
  [ -n "${WEIGHTLESS_STEER_GENERATION_DEFAULTS:-}" ] && env_args+=(-e "WEIGHTLESS_STEER_GENERATION_DEFAULTS=${WEIGHTLESS_STEER_GENERATION_DEFAULTS}")
fi
for m in ${EXTRA_MOUNTS:-}; do run_args+=(-v "$m"); done

GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.89}"
# Default KV pool cap: 19.00 GiB (~1.85M guaranteed concurrent-prefill tokens, 1.77x @ 1M /
# 3.53x @ 524K; ~3.08M steady decode/cache tokens) when HCA SP Full-Heads is enabled
# (utilizing +1.00 GiB of Wave 7's -1.18 GiB/rank prefill buffer deduplication while
# preserving ~7.2-7.4 GiB steady head MemAvailable and >4.0 GiB startup/stress floors),
# or 21.00 GiB when off.
if [ "${SPARK_ERNIE_HCA_SP_FULL_HEADS}" != "0" ]; then
  _DEFAULT_KV_BYTES="20401094656"
  _DEFAULT_NON_KV_GIB="87.0"
else
  _DEFAULT_KV_BYTES="22548578304"
  _DEFAULT_NON_KV_GIB="84.0"
fi
COLD_JIT_KV_RESERVE_BYTES="${COLD_JIT_KV_RESERVE_BYTES:-1610612736}"
KV_CACHE_MAX_BYTES="${KV_CACHE_MAX_BYTES:-${_DEFAULT_KV_BYTES}}"
ERNIE_NON_KV_RSS_GIB="${ERNIE_NON_KV_RSS_GIB:-${_DEFAULT_NON_KV_GIB}}"
MIN_STEADY_HEADROOM_GIB="${MIN_STEADY_HEADROOM_GIB:-7.2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16896}"
MAX_NUM_SCHEDULED_TOKENS="${MAX_NUM_SCHEDULED_TOKENS:-2048}"
ENABLE_FLASHINDEXER="${ENABLE_FLASHINDEXER:-1}"
FLASHINDEXER_MIN_KV_LEN="${FLASHINDEXER_MIN_KV_LEN:-262144}"
env_args+=(-e "SPARK_ERNIE_FLASHINDEXER_MIN_KV_LEN=${FLASHINDEXER_MIN_KV_LEN}")

read -r -a _served_model_names <<<"$SERVED_MODEL_NAME"
if [ "${LEGACY_ERNIE_ALIAS}" = "1" ]; then
  _has_legacy=0
  for _m in "${_served_model_names[@]}"; do
    [ "$_m" = "ernie" ] && _has_legacy=1
  done
  [ "$_has_legacy" = "0" ] && _served_model_names+=("ernie")
fi
if [ -n "${WEIGHTLESS_STEER_PATH:-}" ] && [ -n "${WEIGHTLESS_STEER_MODEL:-}" ]; then
  _has_steered=0
  for _m in "${_served_model_names[@]}"; do
    [ "$_m" = "$WEIGHTLESS_STEER_MODEL" ] && _has_steered=1
  done
  [ "$_has_steered" = "0" ] && _served_model_names+=("$WEIGHTLESS_STEER_MODEL")
fi
serve=(
  /models/ernie --served-model-name "${_served_model_names[@]}" --host "$API_HOST" --port "$API_PORT" --trust-remote-code
  --tensor-parallel-size 2 --nnodes 2 --master-addr "$MASTER" --master-port 29501
  --load-format direct
  --moe-backend tilelang --kv-cache-dtype fp8 --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 8
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" --max-num-scheduled-tokens "$MAX_NUM_SCHEDULED_TOKENS" --gpu-memory-utilization "$GPU_MEM_UTIL"
  --prefill-yield short --prefill-yield-limit-s 10 --async-scheduling --mm-processor-cache-gb 0
  --compilation-config '{"max_cudagraph_capture_size": 64}'
  --kernel-config '{"linear_backend": "tilelang"}'
  --reasoning-parser ernie5 --tool-call-parser ernie5 --enable-auto-tool-choice
  --enable-prompt-tokens-details
)
if [ "$ENABLE_FLASHINDEXER" = "1" ]; then
  serve+=(--hf-overrides '{"enable_flashindexer": true}')
fi
KV_OFFLOAD_STAGING_BYTES="${KV_OFFLOAD_STAGING_BYTES:-268435456}"
if [ -n "${KV_OFFLOAD_DIR:-}" ]; then
  KV_OFFLOAD_NVME_BYTES="${KV_OFFLOAD_NVME_BYTES:-137438953472}"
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

probe_health_code() {
  local local_host="$API_HOST"
  if [ "$local_host" = "0.0.0.0" ] || [ "$local_host" = "::" ]; then
    local_host="127.0.0.1"
  fi
  local code=""
  code="$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://${local_host}:${API_PORT}/health" 2>/dev/null || true)"
  if [ "$code" = "200" ]; then
    printf '%s' "$code"
    return 0
  fi
  code="$(ssh "$HEAD" "curl -s -m 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:${API_PORT}/health 2>/dev/null || true")"
  printf '%s' "$code"
  [ "$code" = "200" ]
}

wait_for_health() {
  local deadline=$((SECONDS + WAIT_HEALTH_SECONDS))
  local tick=0
  while ((SECONDS < deadline)); do
    if probe_health_code >/dev/null; then
      echo "API healthy at http://${API_HOST}:${API_PORT}/health (PROFILE=${PROFILE})"
      return 0
    fi
    if ((tick % 5 == 0)); then
      for node in "$HEAD" "$WORKER"; do
        local running
        running="$(ssh "$node" "docker inspect --format '{{.State.Running}}' $NAME 2>/dev/null || true")"
        if [ "$running" != "true" ]; then
          echo "$node: container $NAME stopped before becoming healthy" >&2
          for n in "$HEAD" "$WORKER"; do stop_memguard "$n"; done
          ssh "$node" "docker logs --tail 60 $NAME 2>&1 | grep -v VLLM_API_KEY || true" >&2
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
      ssh "$node" "docker image inspect $image >/dev/null && test -f $MODEL/config.json"         || { echo "$node: missing $image or $MODEL" >&2; exit 1; }
      if [ -n "${WEIGHTLESS_STEER_PATH:-}" ]; then
        ssh "$node" "test -f $(printf '%q' "$WEIGHTLESS_STEER_PATH")" || { echo "$node: missing WEIGHTLESS_STEER_PATH=$WEIGHTLESS_STEER_PATH" >&2; exit 1; }
      fi
      mem_total_kb="$(ssh "$node" "awk '/^MemTotal:/ {print \$2}' /proc/meminfo")"
      if [ -n "$mem_total_kb" ] && [ "$mem_total_kb" -lt 128000000 ]; then
        mem_gib="$(awk -v kb="$mem_total_kb" 'BEGIN {printf "%.1f", kb / 1048576}')"
        echo "INFO: $node MemTotal is ${mem_gib} GiB; KV_CACHE_MAX_BYTES=${KV_CACHE_MAX_BYTES}, GPU_MEM_UTIL=${GPU_MEM_UTIL}." >&2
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

    # Physical-UMA coexistence-safe KV pool cap (`KV_CACHE_MAX_BYTES`).
    # Automatically deducts NVMe pinned staging (`KV_OFFLOAD_STAGING_BYTES`) and,
    # when TileLang cubin cache is cold (<100 cubins), a temporary 1.50 GiB margin
    # for first-boot nvcc/ptxas subprocess RSS, then clamps downward to `allow_b`
    # instead of falling back to `--gpu-memory-utilization` (which can overshoot).
    eff_cap_bytes="$KV_CACHE_MAX_BYTES"
    if [ -n "${KV_OFFLOAD_DIR:-}" ] && [ "$eff_cap_bytes" -gt "$KV_OFFLOAD_STAGING_BYTES" ]; then
      eff_cap_bytes=$(( eff_cap_bytes - KV_OFFLOAD_STAGING_BYTES ))
    fi
    if [ "$COLD_JIT_KV_RESERVE_BYTES" -gt 0 ] && [ "$eff_cap_bytes" -gt "$COLD_JIT_KV_RESERVE_BYTES" ]; then
      min_cubins=999999
      for node in "$HEAD" "$WORKER"; do
        cnt="$(ssh "$node" "d=\"$CACHE_DIR/tilelang\"; [ -d \"\$d\" ] && find \"\$d\" -name '*.cubin' 2>/dev/null | wc -l || echo 0")"
        cnt="${cnt//[[:space:]]/}"
        [ -n "$cnt" ] || cnt=0
        (( cnt < min_cubins )) && min_cubins="$cnt"
      done
      if (( min_cubins < 100 )); then
        eff_cap_bytes=$(( eff_cap_bytes - COLD_JIT_KV_RESERVE_BYTES ))
        echo "INFO: Cold TileLang cache detected (min_cubins=${min_cubins} < 100); reserving $(awk -v b="$COLD_JIT_KV_RESERVE_BYTES" 'BEGIN{printf "%.2f", b/1073741824.0}') GiB temporary JIT RSS margin." >&2
      fi
    fi
    if [ "$eff_cap_bytes" -gt 0 ]; then
      head_avail_kb="$(ssh "$HEAD" "awk '/^MemAvailable:/ {print \$2}' /proc/meminfo")"
      worker_avail_kb="$(ssh "$WORKER" "awk '/^MemAvailable:/ {print \$2}' /proc/meminfo")"
      min_avail_kb=$(( head_avail_kb < worker_avail_kb ? head_avail_kb : worker_avail_kb ))
      kv_decision="$(awk \
        -v avail_kb="$min_avail_kb" \
        -v non_kv_gib="$ERNIE_NON_KV_RSS_GIB" \
        -v headroom_gib="$MIN_STEADY_HEADROOM_GIB" \
        -v cap_bytes="$eff_cap_bytes" \
        'BEGIN {
          avail_b = avail_kb * 1024.0;
          allow_b = avail_b - (non_kv_gib + headroom_gib) * 1073741824.0;
          floor_b = 4.0 * 1073741824.0;
          if (allow_b >= cap_bytes) {
            mode = "cap";
            use_b = cap_bytes;
          } else {
            mode = "clamp";
            use_b = (allow_b > floor_b) ? allow_b : floor_b;
          }
          use_aligned = int(use_b / 1048576.0) * 1048576;
          printf "%s %.0f %.2f %.2f %.2f %.2f", mode, use_aligned, use_aligned/1073741824.0, avail_b/1073741824.0, allow_b/1073741824.0, cap_bytes/1073741824.0;
        }')"
      read -r kv_mode use_kv_bytes use_kv_gib min_avail_gib allow_kv_gib cap_kv_gib <<<"$kv_decision"
      serve+=(--kv-cache-memory-bytes "$use_kv_bytes")
      if [ "$kv_mode" = "cap" ]; then
        echo "INFO: KV pool cap active: --kv-cache-memory-bytes ${use_kv_bytes} (${use_kv_gib} GiB; min_avail=${min_avail_gib} GiB, allow_kv=${allow_kv_gib} GiB)" >&2
      else
        echo "INFO: KV pool coexistence clamp active: --kv-cache-memory-bytes ${use_kv_bytes} (${use_kv_gib} GiB clamped from ${cap_kv_gib} GiB; min_avail=${min_avail_gib} GiB, allow_kv=${allow_kv_gib} GiB)" >&2
      fi
    fi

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
    if [ "${NO_WAIT:-0}" != "1" ]; then
      wait_for_health
      if [ "$MEMGUARD_ENABLE" = "1" ]; then
        arm_memguard "$HEAD" steady running
        arm_memguard "$WORKER" steady running
      fi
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
    echo "health $(probe_health_code || true)"
    ;;
  *)
    sed -n '2,7p' "$0"; exit 2 ;;
esac
