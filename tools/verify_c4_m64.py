#!/usr/bin/env python3
"""Verify M <= 64 batch invariance (Checks 1-4: C=1..4, seq > 128) against an OpenAI-compatible server.

Checks that greedy (temperature=0) tokens and top-1 logprobs for identical prompts
match with 0.000000 max_dlp across the M <= 64 decode/verify region:
  - Check 1: Single-request C=1 references (4 short prompts, total prompt tokens <= 64)
  - Check 2: Concurrent C=2 and C=3 batches (sum_pt <= 64, max_tokens=64)
  - Check 3: Concurrent C=4 batch (sum_pt <= 64, max_tokens=64)
  - Check 4: Concurrent C=4 with max_tokens=160 (seq_len > 128 -> DSA/HCA active)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import urllib.request

PROMPTS = [
    ("p0", "Explain TCP vs UDP briefly:\n1."),
    ("p1", "Python function gcd(a, b):\ndef"),
    ("p2", "Three financial statements are:\n1."),
    ("p3", "Raft leader election works by"),
]


def resolve_model(url: str, requested: str | None) -> str:
    if requested:
        return requested
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=10) as resp:
            data = json.loads(resp.read()).get("data") or []
        ids = [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
        if "ERNIE-5.5-Flash-Preview" in ids:
            return "ERNIE-5.5-Flash-Preview"
        if ids:
            return ids[0]
    except Exception:
        pass
    return "ERNIE-5.5-Flash-Preview"


def query(
    url: str, prompt: str, max_tokens: int, model: str = "ERNIE-5.5-Flash-Preview"
) -> tuple[list[str], list[float], int]:
    body = {
        "model": model,
        "prompt": prompt,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "logprobs": 1,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read())
    lp = d["choices"][0]["logprobs"]
    toks = list(lp["tokens"])
    lps = [float(x) for x in lp["token_logprobs"]]
    pt = int(d["usage"]["prompt_tokens"])
    return toks, lps, pt


def compare(
    ref: tuple[list[str], list[float], int], got: tuple[list[str], list[float], int]
) -> tuple[bool, float]:
    n = min(len(ref[0]), len(got[0]))
    exact = ref[0][:n] == got[0][:n] and len(ref[0]) == len(got[0])
    max_dlp = max((abs(ref[1][i] - got[1][i]) for i in range(n)), default=0.0)
    return exact, max_dlp


def run_batch(
    url: str, items: list[tuple[str, str]], max_tokens: int, model: str = "ERNIE-5.5-Flash-Preview"
) -> list[tuple[str, tuple[list[str], list[float], int]]]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(items)) as ex:
        futs = [(n, ex.submit(query, url, t, max_tokens, model)) for n, t in items]
        return [(n, f.result()) for n, f in futs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="", help="Served model ID (auto-detected if omitted)")
    ap.add_argument("--quick", action="store_true", help="Skip Check 4 (160 tok)")
    args = ap.parse_args()
    model = resolve_model(args.url, args.model)

    # Check 1: C=1 references at max_tokens=160 (prefix 64 used for Checks 2-3)
    ref_len = 64 if args.quick else 160
    refs = {}
    sum_pt = 0
    for name, text in PROMPTS:
        toks, lps, pt = query(args.url, text, ref_len, model)
        refs[name] = (toks, lps, pt)
        sum_pt += pt
    print(f"Check 1 (C=1 refs, model={model}): {len(refs)} prompts, sum_pt={sum_pt} (<=64: {sum_pt <= 64}), ref_len={ref_len}")
    assert sum_pt <= 64, f"Total prompt tokens {sum_pt} exceeds 64!"

    overall_pass = True
    worst_dlp = 0.0

    # Check 2: C=2 & C=3 concurrent (max_tokens=64)
    for k in (2, 3):
        res = run_batch(args.url, PROMPTS[:k], 64, model)
        ok, dlp = True, 0.0
        for n, g in res:
            ref64 = (refs[n][0][:64], refs[n][1][:64], refs[n][2])
            eq, d = compare(ref64, g)
            ok &= eq and d == 0.0
            dlp = max(dlp, d)
        print(f"Check 2 (C={k}, max_tokens=64): PASS={ok} max_dlp={dlp:.6f}")
        overall_pass &= ok
        worst_dlp = max(worst_dlp, dlp)

    # Check 3: C=4 concurrent (max_tokens=64)
    res4 = run_batch(args.url, PROMPTS, 64, model)
    ok3, dlp3 = True, 0.0
    for n, g in res4:
        ref64 = (refs[n][0][:64], refs[n][1][:64], refs[n][2])
        eq, d = compare(ref64, g)
        ok3 &= eq and d == 0.0
        dlp3 = max(dlp3, d)
    print(f"Check 3 (C=4, max_tokens=64): PASS={ok3} max_dlp={dlp3:.6f}")
    overall_pass &= ok3
    worst_dlp = max(worst_dlp, dlp3)

    # Check 4: C=4 concurrent (max_tokens=160 -> seq > 128 DSA/HCA active)
    if not args.quick:
        res4_long = run_batch(args.url, PROMPTS, 160, model)
        ok4, dlp4 = True, 0.0
        for n, g in res4_long:
            eq, d = compare(refs[n], g)
            ok4 &= eq and d == 0.0
            dlp4 = max(dlp4, d)
        print(f"Check 4 (C=4, max_tokens=160, seq>128): PASS={ok4} max_dlp={dlp4:.6f}")
        overall_pass &= ok4
        worst_dlp = max(worst_dlp, dlp4)

    print(f"OVERALL_M64_C4_PASS={overall_pass} worst_max_dlp={worst_dlp:.6f}")
    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
