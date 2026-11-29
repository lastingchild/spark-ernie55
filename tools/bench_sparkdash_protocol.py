#!/usr/bin/env python3
"""Standalone benchmark reproducing the sparkDash PrefillBench & DecodeBench protocols.

Measures:
  1. PrefillBench: sequential unique-prefix prompts (4K..128K) with 16-token
     fixed-overhead calibration and median throughput across repeats.
  2. DecodeBench: concurrent streaming decode throughput for `structured`,
     `code`, and `prose` prompts with `thinking=false` and/or `thinking=true`
     (decode tok/s = (completion_tokens - 1) / (t_last - t_first)).

Usage:
  python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8100 --mode all
  python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8100 --mode decode --thinking both
  python3 tools/bench_sparkdash_protocol.py --url http://127.0.0.1:8100 --mode prefill --sizes 4096,8192,16384,32768,65536,131072
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request
from typing import Any

DECODE_PROMPTS = {
    "structured": (
        "Count from 1 to 200, one number per line, with no extra commentary."
    ),
    "code": (
        "Write a clean, self-contained Python implementation of a thread-safe LRU cache "
        "with TTL expiration, doubly-linked list + dict storage, and unit tests."
    ),
    "prose": (
        "Write a clear, well-structured essay explaining how maritime trade networks "
        "shaped economic and cultural exchange across East Asia from the 10th to the 18th century."
    ),
}

FILLER_UNIT = (
    "The quick brown fox jumps over the lazy dog near the quiet harbor while "
    "distant ships unload cargo under clear autumn skies. "
)


def percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def stream_chat(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    thinking: bool | None = None,
    timeout: float = 360.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": thinking}

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    itl_ms: list[float] = []
    chunks = 0
    usage: dict[str, Any] | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (
                    delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("reasoning_content")
                    or ""
                )
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_last is not None:
                        itl_ms.append((now - t_last) * 1000.0)
                    t_last = now
                    chunks += 1

    t_end = time.perf_counter()
    pt = int(usage["prompt_tokens"]) if usage and "prompt_tokens" in usage else 0
    ct = (
        int(usage["completion_tokens"])
        if usage and "completion_tokens" in usage
        else chunks
    )
    ttft_ms = ((t_first - t0) if t_first is not None else (t_end - t0)) * 1000.0
    decode_s = max((t_last - t_first) if (t_first and t_last) else 1e-6, 1e-6)
    decode_tps = (ct - 1) / decode_s if ct > 1 else 0.0
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_ms": ttft_ms,
        "duration_ms": (t_end - t0) * 1000.0,
        "decode_tps": decode_tps,
        "itl_ms": itl_ms,
        "itl_p50_ms": percentile(itl_ms, 0.50),
        "itl_p95_ms": percentile(itl_ms, 0.95),
    }


def run_prefill_bench(
    base_url: str, model: str, sizes: list[int]
) -> list[dict[str, Any]]:
    print("=== PrefillBench (sparkDash protocol) ===")
    # Warmup (~512 tokens)
    stream_chat(
        base_url,
        model,
        f"[warmup-{time.time_ns()}] " + FILLER_UNIT * 22 + "\nReply with OK.",
        max_tokens=8,
        temperature=0.0,
    )

    # Calibrate fixed per-request overhead (3 samples of ~16 tokens)
    cal_ttfts = []
    for i in range(3):
        res = stream_chat(
            base_url,
            model,
            f"[cal-{i}-{time.time_ns()}] Reply with the word OK.",
            max_tokens=8,
            temperature=0.0,
        )
        cal_ttfts.append(res["ttft_ms"])
    overhead_ms = statistics.median(cal_ttfts)
    print(f"Calibrated fixed overhead: {overhead_ms:.2f} ms (samples={[round(x, 1) for x in cal_ttfts]})")

    rows = []
    # ~24 tokens per FILLER_UNIT
    for target in sizes:
        repeats = 3 if target <= 32768 else (2 if target <= 131072 else 1)
        reps = max(1, int(target / 24))
        ttfts = []
        pts = []
        tps_list = []
        for r in range(repeats):
            prompt = (
                f"[pf-{target}-{r}-{time.time_ns()}] "
                + (FILLER_UNIT * reps)
                + "\nReply with OK."
            )
            res = stream_chat(
                base_url,
                model,
                prompt,
                max_tokens=8,
                temperature=0.0,
            )
            adj_ms = max(res["ttft_ms"] - min(overhead_ms, res["ttft_ms"] * 0.5), 1.0)
            tps = (res["prompt_tokens"] / adj_ms) * 1000.0
            ttfts.append(res["ttft_ms"])
            pts.append(res["prompt_tokens"])
            tps_list.append(tps)
        row = {
            "target_tokens": target,
            "prompt_tokens": int(statistics.median(pts)),
            "median_ttft_ms": round(statistics.median(ttfts), 2),
            "ttft_p50_ms": round(percentile(ttfts, 0.50), 2),
            "ttft_p95_ms": round(percentile(ttfts, 0.95), 2),
            "median_tps": round(statistics.median(tps_list), 2),
            "repeats": repeats,
        }
        rows.append(row)
        print(
            f"  {target:>6d} tok | pt={row['prompt_tokens']:>6d} | "
            f"ttft p50={row['ttft_p50_ms']/1000:6.3f}s p95={row['ttft_p95_ms']/1000:6.3f}s | "
            f"prefill={row['median_tps']:7.1f} tok/s (n={repeats})"
        )
    return rows


def run_decode_bench(
    base_url: str,
    model: str,
    thinking_modes: list[bool],
    max_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    decode_repeats: int = 0,
) -> list[dict[str, Any]]:
    print("\n=== DecodeBench (sparkDash protocol) ===")
    # Warmup
    stream_chat(
        base_url,
        model,
        "Count from 1 to 10.",
        max_tokens=32,
        temperature=temperature,
        top_p=top_p,
        thinking=False,
    )

    plan = [
        ("structured", [1, 2, 4, 8]),
        ("code", [1, 2, 4, 8]),
        ("prose", [1, 2, 4, 8]),
    ]
    out_rows = []
    for thinking in thinking_modes:
        print(f"\n--- thinking={str(thinking).lower()} (max_tokens={max_tokens}, T={temperature}, top_p={top_p}) ---")
        for ptype, conc_list in plan:
            base_prompt = DECODE_PROMPTS[ptype]
            for c in conc_list:
                reps = decode_repeats if decode_repeats > 0 else (3 if c == 1 else 1)
                run_mean_tps: list[float] = []
                run_agg_tps: list[float] = []
                all_ttfts: list[float] = []
                all_e2es: list[float] = []
                all_itl: list[float] = []
                total_tokens = 0
                for rep in range(reps):
                    prompts = [
                        f"[{ptype}-{c}-{rep}-{i}-{time.time_ns()}] {base_prompt}"
                        for i in range(c)
                    ]
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                        results = list(
                            ex.map(
                                lambda p: stream_chat(
                                    base_url,
                                    model,
                                    p,
                                    max_tokens=max_tokens,
                                    temperature=temperature,
                                    top_p=top_p,
                                    thinking=thinking,
                                ),
                                prompts,
                            )
                        )
                    wall_s = time.perf_counter() - t0
                    ttfts = [r["ttft_ms"] for r in results]
                    e2es = [r["duration_ms"] for r in results]
                    med_ttft = statistics.median(ttfts)
                    tot_dec = sum(max(r["completion_tokens"] - 1, 0) for r in results)
                    run_mean_tps.append(statistics.mean(r["decode_tps"] for r in results))
                    run_agg_tps.append(tot_dec / max(wall_s - med_ttft / 1000.0, 1e-3))
                    all_ttfts.extend(ttfts)
                    all_e2es.extend(e2es)
                    all_itl.extend(x for r in results for x in r["itl_ms"])
                    total_tokens += sum(r["completion_tokens"] for r in results)

                row = {
                    "thinking": thinking,
                    "prompt_type": ptype,
                    "concurrency": c,
                    "repeats": reps,
                    "mean_per_stream_tps": round(statistics.median(run_mean_tps), 2),
                    "aggregate_tps": round(statistics.median(run_agg_tps), 2),
                    "median_ttft_ms": round(statistics.median(all_ttfts), 2),
                    "ttft_p50_ms": round(percentile(all_ttfts, 0.50), 2),
                    "ttft_p95_ms": round(percentile(all_ttfts, 0.95), 2),
                    "itl_p50_ms": round(percentile(all_itl, 0.50), 2),
                    "itl_p95_ms": round(percentile(all_itl, 0.95), 2),
                    "e2e_p50_ms": round(percentile(all_e2es, 0.50), 2),
                    "e2e_p95_ms": round(percentile(all_e2es, 0.95), 2),
                    "total_tokens": total_tokens,
                }
                out_rows.append(row)
                print(
                    f"  {ptype:10s} C={c} (n={reps}) | per-stream={row['mean_per_stream_tps']:6.1f} tok/s | "
                    f"agg={row['aggregate_tps']:6.1f} tok/s | "
                    f"ttft(p50/p95)={row['ttft_p50_ms']:5.1f}/{row['ttft_p95_ms']:5.1f} ms | "
                    f"itl(p50/p95)={row['itl_p50_ms']:5.1f}/{row['itl_p95_ms']:5.1f} ms"
                )
    return out_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="sparkDash-protocol Prefill & Decode benchmark")
    ap.add_argument("--url", default="http://127.0.0.1:8100", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="ernie", help="Served model ID")
    ap.add_argument("--mode", choices=("all", "prefill", "decode"), default="all")
    ap.add_argument("--thinking", choices=("false", "true", "both"), default="false")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument(
        "--decode-repeats",
        type=int,
        default=0,
        help="Repeats per decode concurrency (0 = auto: 3 for C=1, 1 for C>1)",
    )
    ap.add_argument(
        "--sizes",
        default="4096,8192,16384,32768,65536,131072",
        help="Comma-separated prefill context sizes",
    )
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    summary: dict[str, Any] = {"url": args.url, "model": args.model}
    if args.mode in ("all", "decode"):
        modes = [False, True] if args.thinking == "both" else [args.thinking == "true"]
        summary["decode"] = run_decode_bench(
            args.url,
            args.model,
            modes,
            args.max_tokens,
            args.temperature,
            args.top_p,
            args.decode_repeats,
        )
    if args.mode in ("all", "prefill"):
        sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
        summary["prefill"] = run_prefill_bench(args.url, args.model, sizes)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
