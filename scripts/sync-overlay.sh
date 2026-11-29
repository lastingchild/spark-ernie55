#!/usr/bin/env bash
# Export the vLLM Python overlay (VLLM_BASE_REV..HEAD) from a local vllm-ernie checkout
# into overlay/ so Dockerfile remains 100% standalone.
#   scripts/sync-overlay.sh [path/to/vllm-ernie]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TREE="${1:-$HOME/repos/vllm-ernie}"
VLLM_BASE_REV="${VLLM_BASE_REV:-19f2c20ed4d64ae22bd009ceacadd85e2a81e354}"

[ -d "$TREE/.git" ] || { echo "vLLM git repo not found at $TREE" >&2; exit 1; }
[ -z "$(git -C "$TREE" status --porcelain --untracked-files=no)" ] \
  || { echo "$TREE has uncommitted tracked changes" >&2; exit 1; }

REV="$(git -C "$TREE" rev-parse --short=9 HEAD)"
rm -rf "$ROOT/overlay/vllm" "$ROOT/overlay/requirements"
mkdir -p "$ROOT/overlay/vllm" "$ROOT/overlay/requirements"

git -C "$TREE" diff --no-renames -z --name-only --diff-filter=AM "$VLLM_BASE_REV" HEAD -- vllm/ \
  | (cd "$TREE" && xargs -0 tar -cf -) | tar -x -C "$ROOT/overlay"
cp "$TREE/requirements/cuda.txt" "$ROOT/overlay/requirements/cuda.txt"
git -C "$TREE" diff --no-renames --name-only --diff-filter=D "$VLLM_BASE_REV" HEAD -- vllm/ \
  | sed 's|^vllm/||' > "$ROOT/overlay/deleted.txt"
printf '%s\n' "$REV" > "$ROOT/overlay/VLLM_REV"

echo "Synced overlay: $(find "$ROOT/overlay/vllm" -type f | wc -l) files (rev $REV)"
