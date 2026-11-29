"""Sweep decode tiles of DeepSeek V4.1's block-32 MXFP8 GEMM on ERNIE 5.5's dense FP8 shapes (GB10).

    fp8_sweep.py [--shapes N:K,...] [--heights 16,64]

For each (N, K) and decode tile height, compiles every (block_N, block_K, num_stages, threads,
tile_contiguous) the kernel accepts, checks each output equals the default tile's (a tile only
changes speed), and times the GEMM alone with a cold L2 (a 128 MiB write before each launch).
Prints the default and the best tile with time and share of GB10's 273 GB/s, and a table entry
for gemm.py (DECODE_FP8_CONFIGS / TILE_CONTIGUOUS_FP8). Weights and scales are random; the
timing does not depend on values.
"""

import argparse
import itertools
import sys

import torch

# TP2 shapes of ERNIE 5.5's dense FP8 projections (see linear_check.py).
SHAPES = [
    (1536, 4096), (1600, 4096), (16384, 1024), (8192, 1024), (4096, 1024),
    (4096, 4096), (4096, 8192), (2048, 4096), (4096, 2048), (14336, 4096), (4096, 7168),
]
BANDWIDTH = 273e9


def candidates(n, k):
    for block_N, block_K, stages, threads, tc in itertools.product(
        (32, 64, 128), (128, 256), (2, 3, 4), (128, 256), (False, True)
    ):
        if n % block_N or k % block_K:
            continue
        if tc and (n % 128 or k % 128 or 128 % block_N):
            continue
        yield dict(block_N=block_N, block_K=block_K, num_stages=stages, threads=threads, tile_contiguous=tc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shapes", default="")
    ap.add_argument("--heights", default="16,64")
    args = ap.parse_args()
    shapes = [tuple(int(v) for v in s.split(":")) for s in args.shapes.split(",")] if args.shapes else SHAPES
    heights = [int(h) for h in args.heights.split(",")]

    import tilelang

    from vllm.models.deepseek_v4_1.tilelang import gemm as G
    from vllm.models.deepseek_v4_1.tilelang import pdl

    torch.manual_seed(0)
    flush = torch.empty(32 * 1024 * 1024, dtype=torch.float32, device="cuda")
    entries = {}
    for n, k in shapes:
        weight = (torch.randn(n, k, device="cuda") * 0.1).to(torch.float8_e4m3fn)
        scales = torch.randint(120, 130, (n // 32, k // 32), dtype=torch.uint8, device="cuda")
        weight_sf = G.pack_scale_words(scales)
        packed = G.pack_weight_tiles(weight) if n % 128 == 0 and k % 128 == 0 else None
        for height in heights:
            x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
            xq = torch.zeros(height, k, dtype=torch.float8_e4m3fn, device="cuda")
            sf = torch.zeros(height, G.scale_words(k), dtype=torch.int32, device="cuda")
            pdl.per_token_cast(x, "e4m3", G.SF_BLOCK, round_sf=True, use_packed_ue8m0=True, out=(xq[:1], sf[:1]))
            default = G.fp8_decode_config(n, k, height)
            default.pop("block_M")
            configs = [dict(default, tile_contiguous=False)] + list(candidates(n, k))
            calls = [(G.mxfp8_gemm_decode, (n, k), dict(c, block_M=height, padded_rows=True)) for c in configs]
            try:
                tilelang.prepare(calls)
            except Exception as e:  # a tile the compiler rejects is skipped below
                print(f"  prepare: {type(e).__name__}: {str(e)[:120]}", flush=True)
            out_ref = None
            results = []
            for c in configs:
                try:
                    kernel = G.mxfp8_gemm_decode(n, k, block_M=height, padded_rows=True, **c)
                except Exception:
                    continue
                w = packed if c["tile_contiguous"] else weight
                out = torch.empty(1, n, dtype=torch.bfloat16, device="cuda")
                try:
                    kernel(xq, w, sf.view(torch.uint32), weight_sf, out)
                    torch.cuda.synchronize()
                except Exception:  # e.g. more shared memory than GB10's 99 KiB
                    continue
                if out_ref is None:
                    out_ref = out.clone()
                elif not torch.equal(out, out_ref):
                    print(f"  {c}: output differs from the default tile", flush=True)
                    continue
                times = []
                for _ in range(15):
                    flush.add_(1)
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    kernel(xq, w, sf.view(torch.uint32), weight_sf, out)
                    e.record()
                    e.synchronize()
                    times.append(s.elapsed_time(e) * 1000)
                results.append((sorted(times)[len(times) // 2], c))
            t0 = results[0][0]
            best_t, best = min(results, key=lambda r: r[0])
            bw = lambda t: n * k / (t * 1e-6) / BANDWIDTH  # noqa: E731
            print(f"({n:5}, {k:5}) M{height:<3} default {t0:7.1f} us ({bw(t0):4.0%})  best {best_t:7.1f} us ({bw(best_t):4.0%})  {best}  [{len(results)} tiles]", flush=True)
            entries.setdefault((n, k), {})[height] = best
    print("\n# DECODE_FP8_CONFIGS entries (fp8_sweep.py on GB10)")
    for key, by_height in entries.items():
        tc = all(c["tile_contiguous"] for c in by_height.values())
        print(f"    {key}: {{  # tile_contiguous={tc}")
        for h, c in by_height.items():
            d = {k: v for k, v in c.items() if k != "tile_contiguous"}
            print(f"        {h}: dict({', '.join(f'{k}={v}' for k, v in d.items())}),")
        print("    },")


if __name__ == "__main__":
    sys.exit(main())
