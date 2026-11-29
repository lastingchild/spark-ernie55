#!/usr/bin/env bash
# Fast dev-loop sync: rsync Python files from a local vllm-ernie checkout to Spark nodes'
# ~/vllm-dev/vllm (used with DEV_TREE=1 in tp2.sh). First run seeds ~/vllm-dev from the image.
#   scripts/dev-sync.sh [node ...]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/.env.local" ] && source "$ROOT/.env.local"

REV="$(tr -d '[:space:]' < "$ROOT/overlay/VLLM_REV")"
TREE="${TREE:-$HOME/repos/vllm-ernie}"
BASE_IMAGE="${BASE_IMAGE:-spark-ernie55:$REV}"
VLLM_DEV="${VLLM_DEV:-\$HOME/vllm-dev}"

if [ "$#" -gt 0 ]; then
  NODES=("$@")
elif [ -n "${NODES:-}" ]; then
  read -r -a NODES <<< "$NODES"
else
  NODES=("${HEAD:-spark-head}" "${WORKER:-spark-worker}")
fi

for node in "${NODES[@]}"; do
  if ! ssh "$node" "test -d \"$VLLM_DEV/vllm\""; then
    echo "[$node] seeding $VLLM_DEV from $BASE_IMAGE (one-time, preserves compiled .so)..."
    ssh "$node" "mkdir -p \"$VLLM_DEV\" && docker run --rm --entrypoint '' -v \"$VLLM_DEV:/out\" $BASE_IMAGE cp -a /opt/spark-ernie55/vllm/. /out/ && sudo chown -R \$(id -u):\$(id -g) \"$VLLM_DEV\""
  fi
done

for node in "${NODES[@]}"; do
  rsync -rtz --include='*/' --include='*.py' --exclude='*' \
    "$TREE/vllm/" "$node:$VLLM_DEV/vllm/"
  echo "[$node] synced $TREE/vllm -> $VLLM_DEV/vllm"
done
