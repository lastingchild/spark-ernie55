#!/usr/bin/env bash
# Build the standalone spark-ernie55 Docker image locally or on a remote Spark node.
#   scripts/build.sh [local|<ssh-node>] [--sync-to <ssh-peer>]
# Defaults: node = HEAD from .env.local (or local if unset).
# Tag = spark-ernie55:<overlay/VLLM_REV>.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

NODE="local"
SYNC_TO=""
if [ $# -ge 1 ] && [[ "$1" != --* ]]; then
  NODE="$1"
  shift
elif [ -n "${HEAD:-}" ]; then
  NODE="$HEAD"
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --sync-to) SYNC_TO="${2:?missing peer}"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

REV="$(tr -d '[:space:]' < "$ROOT/overlay/VLLM_REV")"
IMAGE="${IMAGE_NAME:-spark-ernie55}:${REV}"

echo "Building standalone image $IMAGE on $NODE (vLLM rev $REV)..."

if [ "$NODE" = "local" ]; then
  DOCKER_BUILDKIT=1 docker build \
    -t "$IMAGE" \
    --build-arg "VLLM_REV=$REV" \
    "$ROOT"
else
  tar -C "$ROOT" -cf - \
    Dockerfile \
    requirements \
    patches \
    csrc \
    overlay \
    | ssh "$NODE" "DOCKER_BUILDKIT=1 docker build -t $IMAGE --build-arg VLLM_REV=$REV -"
fi

echo "Built $IMAGE on $NODE"

if [ -n "$SYNC_TO" ]; then
  SYNC_PORT="${SYNC_PORT:-29599}"
  if [ -n "${WORKER_SYNC_IP:-}" ]; then
    echo "Streaming $IMAGE from $NODE to $SYNC_TO directly over ${WORKER_SYNC_IP}:${SYNC_PORT} (zstd)..."
    ssh "$SYNC_TO" "python3 -c 'import socket,sys; s=socket.create_server((\"${WORKER_SYNC_IP}\",${SYNC_PORT}),reuse_port=True); c,_=s.accept(); s.close(); out=sys.stdout.buffer; [out.write(d) for d in iter(lambda:c.recv(4<<20),b\"\")]; out.flush()' | zstd -d | docker load" &
    RECV_PID=$!
    sleep 1
    if [ "$NODE" = "local" ]; then
      docker save "$IMAGE" | zstd -T0 -1 | python3 -c "import socket,sys; c=socket.create_connection((\"${WORKER_SYNC_IP}\",${SYNC_PORT})); inp=sys.stdin.buffer; [c.sendall(d) for d in iter(lambda:inp.read(4<<20),b\"\")]; c.close()"
    else
      ssh "$NODE" "docker save $IMAGE | zstd -T0 -1 | python3 -c 'import socket,sys; c=socket.create_connection((\"${WORKER_SYNC_IP}\",${SYNC_PORT})); inp=sys.stdin.buffer; [c.sendall(d) for d in iter(lambda:inp.read(4<<20),b\"\")]; c.close()'"
    fi
    wait "$RECV_PID"
  else
    echo "Streaming $IMAGE from $NODE to $SYNC_TO via SSH (zstd)..."
    if [ "$NODE" = "local" ]; then
      docker save "$IMAGE" | zstd -T0 -1 | ssh "$SYNC_TO" "zstd -d | docker load"
    else
      ssh "$NODE" "docker save $IMAGE | zstd -T0 -1" | ssh "$SYNC_TO" "zstd -d | docker load"
    fi
  fi
  echo "Synced $IMAGE to $SYNC_TO"
fi
