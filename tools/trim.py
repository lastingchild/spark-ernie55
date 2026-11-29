"""Cut a few decoder layers out of the ERNIE 5.5 Flash checkpoint into a small dev checkpoint.

    python3 trim.py <src checkpoint dir> <dst dir> 0,1,7

Keeps embeddings, lm_head, final norm, mHC head and the listed layers (renumbered 0..n-1), drops the
DSpark draft (``model.mtp.*``), rewrites ``config.json`` (num_hidden_layers, compress_ratios) and
copies tokenizer files. One output shard. Tensor bytes are copied as-is (stdlib only, runs on the
Spark host). The output runs every kernel path of the kept layer kinds but computes nothing
meaningful: it is for code-path and memory tests on one node.
"""

from __future__ import annotations

import json
import pathlib
import re
import shutil
import struct
import sys

LAYER = re.compile(r"^model\.layers\.(\d+)\.")


def read_header(path: pathlib.Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


def renamed(key: str, remap: dict[int, int]) -> str | None:
    if key.startswith("model.mtp."):
        return None
    m = LAYER.match(key)
    if m is None:
        return key
    old = int(m.group(1))
    if old not in remap:
        return None
    return f"model.layers.{remap[old]}." + key[m.end() :]


def trim_file(sources: list[tuple[pathlib.Path, str]], remap, out: pathlib.Path) -> int:
    """Write the kept tensors of the given (file, key) list into one safetensors file."""
    plan = []
    headers: dict[pathlib.Path, tuple[int, dict]] = {}
    offset = 0
    header: dict = {"__metadata__": {"format": "pt"}}
    for src, key in sources:
        new = renamed(key, remap)
        if new is None:
            continue
        if src not in headers:
            headers[src] = read_header(src)
        n, h = headers[src]
        t = h[key]
        a, b = t["data_offsets"]
        header[new] = {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [offset, offset + b - a]}
        plan.append((src, 8 + n + a, b - a))
        offset += b - a
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with out.open("wb") as w:
        w.write(struct.pack("<Q", len(raw)))
        w.write(raw)
        for src, start, size in plan:
            with src.open("rb") as r:
                r.seek(start)
                while size:
                    chunk = r.read(min(size, 1 << 26))
                    w.write(chunk)
                    size -= len(chunk)
    return len(header) - 1


def main() -> None:
    src, dst, layers = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
    keep = [int(x) for x in layers.split(",")]
    remap = {old: new for new, old in enumerate(keep)}
    dst.mkdir(parents=True, exist_ok=False)

    cfg = json.loads((src / "config.json").read_text())
    if max(keep) >= cfg["num_hidden_layers"]:
        sys.exit(f"layer out of range: {keep}")
    cfg["num_hidden_layers"] = len(keep)
    cfg["compress_ratios"] = [cfg["compress_ratios"][i] for i in keep]
    cfg["dspark_target_layer_ids"] = [remap[i] for i in cfg.get("dspark_target_layer_ids", []) if i in remap]
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    weight_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    sources = [(src / f, k) for k, f in sorted(weight_map.items(), key=lambda kv: (kv[1], kv[0]))]
    shard = "model-00001-of-00001.safetensors"
    count = trim_file(sources, remap, dst / shard)
    _, h = read_header(dst / shard)
    index = {"metadata": {}, "weight_map": {k: shard for k in h if k != "__metadata__"}}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    fi = src / "flashindexer" / "flashindexer.safetensors"
    if fi.exists():
        (dst / "flashindexer").mkdir()
        _, fh = read_header(fi)
        trim_file([(fi, k) for k in fh if k != "__metadata__"], remap, dst / "flashindexer" / fi.name)

    for p in src.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name not in (
            "config.json", "model.safetensors.index.json", "_hf_manifest.json"):
            shutil.copy2(p, dst / p.name)
    print(f"{dst}: layers {keep} -> 0..{len(keep) - 1}, {count} tensors")


if __name__ == "__main__":
    main()
