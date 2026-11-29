#!/usr/bin/env bash
# Copy baidu/vLLM-ERNIE's model package into the vLLM tree as vllm/models/ernie5_5.
#   sync-plugin.sh <vLLM-ERNIE checkout> <vllm tree>
# The layout stays the plugin's so a new baidu release diffs file by file.
# patches.py is not copied: its hooks are in-tree edits on the vLLM branch.
set -euo pipefail
src="$1/src/vllm_ernie/models/ernie5_5"
dst="$2/vllm/models/ernie5_5"
[ -d "$src" ] || { echo "no plugin package at $src" >&2; exit 1; }
[ -d "$2/vllm/models" ] || { echo "no vLLM tree at $2" >&2; exit 1; }
rev=$(git -C "$1" rev-parse HEAD 2>/dev/null || echo unknown)
mkdir -p "$dst/nvidia"
for f in $(cd "$src" && find . -name '*.py' ! -name patches.py ! -path './__init__.py'); do
  sed 's/vllm_ernie\.models\.ernie5_5/vllm.models.ernie5_5/g' "$src/$f" > "$dst/$f"
done
echo "$rev" > "$dst/UPSTREAM_REV"
echo "synced baidu/vLLM-ERNIE@$rev -> $dst"
