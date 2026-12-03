#!/usr/bin/env python3
"""Offline ERNIE-5.5 routed-expert E8M0 scale compression audit (Phase 0A).

Scans all target (layers 1..42) and DSpark (mtp 0..2) routed-expert
`weight_scale_inv` (F8_E8M0) tensors directly from safetensors shards on disk
using streaming reads (< 100 MiB RAM), simulating TP2 sharding (rank 0 and
rank 1) and comparing:
  1. Raw UE8M0 storage
  2. Current `scale_codes.py` per-expert 2-bit/4-bit narrow coding
  3. 1-bit CSF with optimal mode base (`{base, base+1}`) + sparse tile exceptions
     (both `uint16` and `uint32` exception record encodings)
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

KEY_RE = re.compile(
    r"^model\.(layers\.(\d+)|mtp\.(\d+))\.block_sparse_moe\.experts\.(\d+)\.(w[123])\.weight_scale_inv$"
)


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return 8 + hlen, hdr


def analyze_matrix_tp2(arr: np.ndarray, proj: str, block_n: int = 128) -> dict:
    """Analyze one expert's [2048, 64] UE8M0 scale matrix under TP2 rank 0."""
    # TP2 rank 0 slice: w1/w3 split along rows [0:1024, 64], w2 split along cols [2048, 0:32]
    if proj in ("w1", "w3"):
        s = arr[: arr.shape[0] // 2, :]
    else:
        s = arr[:, : arr.shape[1] // 2]
    rows, cols = s.shape
    raw_bytes = rows * cols
    emin = int(s.min())
    emax = int(s.max())

    # Current scale_codes.py: per-row min -> span across whole expert
    rmin = s.min(axis=1, keepdims=True)
    rmax = s.max(axis=1, keepdims=True)
    span_max = int((rmax - rmin).max())

    # Optimal mode base per row: choose b maximizing count(s in {b, b+1}).
    # Since span <= 15 typically (check full histogram over row values),
    # vectorized count over candidate offsets d in [0..span_max] from rmin.
    delta = s - rmin  # [rows, cols], uint8
    max_d = int(delta.max())
    # Build counts[rows, max_d + 2] using one-hot comparison if max_d <= 32
    if max_d <= 32:
        # counts[r, d] = sum_c (delta[r, c] == d)
        d_vals = np.arange(max_d + 2, dtype=np.uint8)
        counts = (delta[:, :, None] == d_vals[None, None, :]).sum(axis=1)  # [rows, max_d+2]
        pair_counts = counts[:, :-1] + counts[:, 1:]  # [rows, max_d+1]
        best_off = pair_counts.argmax(axis=1).astype(np.uint8)  # [rows]
        best_hits = pair_counts[np.arange(rows), best_off]
        opt_base = rmin[:, 0] + best_off
        exc_mask = (s != opt_base[:, None]) & (s != (opt_base[:, None] + 1))
    else:
        # Rare fallback for wide rows
        opt_base = rmin[:, 0].copy()
        exc_mask = np.zeros_like(s, dtype=bool)
        for r in range(rows):
            vals, cnts = np.unique(s[r], return_counts=True)
            best_b, best_h = int(vals[0]), -1
            vmap = dict(zip(vals.tolist(), cnts.tolist()))
            for v in vals.tolist():
                h = vmap.get(v, 0) + vmap.get(v + 1, 0)
                if h > best_h:
                    best_h, best_b = h, v
            opt_base[r] = best_b
            exc_mask[r] = (s[r] != best_b) & (s[r] != best_b + 1)

    exc_count = int(exc_mask.sum())

    # Tile-level exception statistics: tiles are [block_n, 4] (one block_K=128 stage)
    assert rows % block_n == 0 and cols % 4 == 0
    tile_exc = exc_mask.reshape(rows // block_n, block_n, cols // 4, 4).sum(axis=(1, 3))
    num_tiles = tile_exc.size
    clean_tiles = int((tile_exc == 0).sum())
    max_exc_per_tile = int(tile_exc.max())

    # Also check 1-bit with row_min (for comparison)
    exc_min_count = int((delta > 1).sum())

    # Also check 2-bit with optimal 4-value window [b..b+3]
    if max_d <= 32 and max_d >= 3:
        w4 = counts[:, :-3] + counts[:, 1:-2] + counts[:, 2:-1] + counts[:, 3:]
        exc_2b_opt = int(raw_bytes - w4.max(axis=1).sum())
    else:
        exc_2b_opt = 0

    return {
        "raw_bytes": raw_bytes,
        "rows": rows,
        "cols": cols,
        "emin": emin,
        "emax": emax,
        "span_max": span_max,
        "exc_1b_opt": exc_count,
        "exc_1b_min": exc_min_count,
        "exc_2b_opt": exc_2b_opt,
        "num_tiles": num_tiles,
        "clean_tiles": clean_tiles,
        "max_exc_per_tile": max_exc_per_tile,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--max-layers", type=int, default=0, help="0 = all layers")
    args = ap.parse_args()

    t0 = time.monotonic()
    index_path = args.model_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]

    by_shard: dict[str, list[tuple[str, str, int, int, str]]] = defaultdict(list)
    for k, shard in weight_map.items():
        m = KEY_RE.match(k)
        if not m:
            continue
        group = "target" if m.group(2) is not None else "mtp"
        layer_id = int(m.group(2) if m.group(2) is not None else m.group(3))
        if args.max_layers > 0 and group == "target" and layer_id > args.max_layers:
            continue
        expert_id = int(m.group(4))
        proj = m.group(5)
        by_shard[shard].append((k, group, layer_id, expert_id, proj))

    # Track per-(group, layer, expert, gemm_group) max span for exact current scale_codes.py narrow test
    # Note: w1 and w3 are fused into w13 in TileLangExperts, so w13 narrow requires BOTH w1 and w3 span <= 3!
    gemm_span: dict[tuple[str, int, int, str], int] = defaultdict(int)
    gemm_raw: dict[tuple[str, int, int, str], int] = defaultdict(int)
    gemm_rows: dict[tuple[str, int, int, str], int] = defaultdict(int)

    stats = {
        "target": defaultdict(int),
        "mtp": defaultdict(int),
    }
    global_min, global_max = 255, 0
    max_exc_tile = 0
    layers_seen = {"target": set(), "mtp": set()}
    experts_seen = {"target": set(), "mtp": set()}

    for shard_name in sorted(by_shard):
        shard_path = args.model_dir / shard_name
        data_offset, hdr = read_safetensors_header(shard_path)
        with shard_path.open("rb") as f:
            for k, group, layer_id, expert_id, proj in by_shard[shard_name]:
                meta = hdr[k]
                shape = meta["shape"]
                s0, s1 = meta["data_offsets"]
                f.seek(data_offset + s0)
                buf = f.read(s1 - s0)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(shape)
                r = analyze_matrix_tp2(arr, proj)

                layers_seen[group].add(layer_id)
                experts_seen[group].add(expert_id)
                global_min = min(global_min, r["emin"])
                global_max = max(global_max, r["emax"])
                max_exc_tile = max(max_exc_tile, r["max_exc_per_tile"])

                st = stats[group]
                st["raw_bytes"] += r["raw_bytes"]
                st["rows"] += r["rows"]
                st["exc_1b_opt"] += r["exc_1b_opt"]
                st["exc_1b_min"] += r["exc_1b_min"]
                st["exc_2b_opt"] += r["exc_2b_opt"]
                st["num_tiles"] += r["num_tiles"]
                st["clean_tiles"] += r["clean_tiles"]

                gg = "w13" if proj in ("w1", "w3") else "w2"
                gkey = (group, layer_id, expert_id, gg)
                gemm_span[gkey] = max(gemm_span[gkey], r["span_max"])
                gemm_raw[gkey] += r["raw_bytes"]
                gemm_rows[gkey] += r["rows"]

    elapsed = time.monotonic() - t0
    print(f"Scanned {len(by_shard)} shards in {elapsed:.1f}s (TP2 Rank-0 slice)")
    print(f"Global UE8M0 range: [{global_min}, {global_max}] (span={global_max - global_min}), max_exc/tile={max_exc_tile}")

    for group in ("target", "mtp"):
        st = stats[group]
        if st["raw_bytes"] == 0:
            continue
        raw = st["raw_bytes"]
        rows = st["rows"]
        tiles = st["num_tiles"]
        clean = st["clean_tiles"]
        exc1 = st["exc_1b_opt"]
        exc1_min = st["exc_1b_min"]
        exc2_opt = st["exc_2b_opt"]

        # Current scale_codes.py accounting
        n_narrow = n_wide = 0
        cur_code_bytes = 0
        w13_narrow = w13_total = w2_narrow = w2_total = 0
        for (g, lid, eid, gg), sp in gemm_span.items():
            if g != group:
                continue
            rb = gemm_raw[(g, lid, eid, gg)]
            is_narrow = sp <= 3
            if is_narrow:
                n_narrow += 1
                cur_code_bytes += rb // 4  # 2 bits/scale
            else:
                n_wide += 1
                cur_code_bytes += rb // 2  # 4 bits/scale
            if gg == "w13":
                w13_total += 1
                w13_narrow += int(is_narrow)
            else:
                w2_total += 1
                w2_narrow += int(is_narrow)
        cur_base_bytes = rows  # 1 B/row
        cur_total = cur_code_bytes + cur_base_bytes

        # 1-bit CSF accounting (per rank)
        csf_base = rows  # 1 B/row
        csf_bits = raw // 8  # 1 bit/scale
        csf_tile_offs_u32 = (tiles + 1) * 4
        csf_exc_u16 = exc1 * 2
        csf_exc_u32 = exc1 * 4
        csf_total_u16 = csf_base + csf_bits + csf_tile_offs_u32 + csf_exc_u16
        csf_total_u32 = csf_base + csf_bits + csf_tile_offs_u32 + csf_exc_u32

        # 2-bit optimal-window + sparse exceptions accounting
        c2_total_u16 = rows + raw // 4 + csf_tile_offs_u32 + exc2_opt * 2

        mib = 1024 * 1024
        print(f"\n=== {group.upper()} ({len(layers_seen[group])} layers x {len(experts_seen[group])} experts, TP2 per rank) ===")
        print(f"  Raw UE8M0:             {raw / mib:8.2f} MiB ({raw:,} scales)")
        print(
            f"  Current scale_codes:   {cur_total / mib:8.2f} MiB "
            f"(narrow w13={w13_narrow}/{w13_total} [{100*w13_narrow/max(1,w13_total):.1f}%], "
            f"w2={w2_narrow}/{w2_total} [{100*w2_narrow/max(1,w2_total):.1f}%], "
            f"codes={cur_code_bytes/mib:.1f} + base={cur_base_bytes/mib:.1f})"
        )
        print(
            f"  1-bit CSF (opt mode):  exc={exc1:,} ({100*exc1/raw:.3f}%) "
            f"[vs row_min exc={exc1_min:,} ({100*exc1_min/raw:.3f}%)], "
            f"clean tiles={clean:,}/{tiles:,} ({100*clean/tiles:.2f}%)"
        )
        print(
            f"    with u16 exc (2B):   {csf_total_u16 / mib:8.2f} MiB "
            f"(base={csf_base/mib:.1f} + bits={csf_bits/mib:.1f} + offs={csf_tile_offs_u32/mib:.1f} + exc={csf_exc_u16/mib:.1f}) "
            f"-> SAVES {(cur_total - csf_total_u16)/mib:+.2f} MiB/rank vs current!"
        )
        print(
            f"    with u32 exc (4B):   {csf_total_u32 / mib:8.2f} MiB "
            f"-> SAVES {(cur_total - csf_total_u32)/mib:+.2f} MiB/rank vs current!"
        )
        print(
            f"  2-bit opt + u16 exc:   {c2_total_u16 / mib:8.2f} MiB "
            f"(exc={exc2_opt:,} [{100*exc2_opt/raw:.4f}%]) "
            f"-> SAVES {(cur_total - c2_total_u16)/mib:+.2f} MiB/rank vs current"
        )


if __name__ == "__main__":
    main()
