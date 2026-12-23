#!/usr/bin/env python3
"""Fixed-seed token-for-token parity verifier for Gumbel-Max coupled speculative decoding.

Collects deterministic fixed-seed outputs from a running server under:
  1. Control verification path: (temperature=1.0, top_p=0.95) at C=1 and C=4
  2. Shard-local temperature-only path: (temperature=0.6, top_p=1.0) at C=1 and C=4
  3. Mixed batch (C=4): 2x greedy (T=0) + 1x (T=0.6, top_p=1.0) + 1x (T=1.0, top_p=0.95)

Workflow:
  # 1. Collect ground-truth reference from a NO_SPEC=1 server:
  python3 tools/verify_gumbel_couple.py collect --url http://<api-host>:8100 --out ref_nospec.json

  # 2. Collect and compare against the reference on a Gumbel-coupled dspark server:
  python3 tools/verify_gumbel_couple.py compare --url http://<api-host>:8100 --ref ref_nospec.json --out cand.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


PROMPTS: list[tuple[str, str]] = [
    ("prose_lighthouse", "Write a detailed narrative essay about how coastal lighthouses evolved from oil lamps to automated Fresnel lenses."),
    ("prose_archivist", "Describe the daily routine of an archivist cataloging nineteenth-century maritime logbooks in a quiet harbor museum."),
    ("prose_bridges", "Explain the architecture, trade routes, and cultural significance of historical stone bridges across mountainous valleys."),
    ("prose_botanist", "Tell a vivid story about a botanical illustrator traveling across islands to sketch rare alpine mosses and ferns."),
    ("code_lru", "Implement a thread-safe LRU cache with TTL expiration in Python without external libraries, including type annotations and edge-case handling."),
    ("code_raft", "Write a concise Python implementation of a deterministic Raft log replication state machine with unit tests."),
    ("code_sql", "Write a PostgreSQL query and schema design for double-entry accounting ledger reconciliation with running balances and audit trails."),
    ("ko_tax_vat", "한국 부가가치세법상 간이과세자와 일반과세자의 세금계산서 발급 의무, 매입세액공제 방식, 전환 시 재고매입세액 정산 절차를 실무 관점에서 정리해 주세요."),
    ("ko_accounting_ifrs", "K-IFRS 제1115호 수익 인식 5단계 모형을 건설업 진행기준 계약에 적용할 때 유의할 회계처리 쟁점을 설명해 주세요."),
    ("ko_prose_seoul", "가을비가 내리는 이른 아침 서울 북촌 골목을 걸으며 보이는 풍경과 소리를 잔잔한 수필 형식으로 묘사해 주세요."),
]


def _post_chat(
    url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "finish_reason": data["choices"][0].get("finish_reason"),
        "usage": data.get("usage", {}),
        "elapsed_s": round(dt, 3),
    }


def _run_suite_case(
    url: str,
    model: str,
    specs: list[dict[str, Any]],
    *,
    concurrency: int,
    max_tokens: int,
    stagger_s: float = 0.0,
) -> list[dict[str, Any]]:
    def _one(idx_spec: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, spec = idx_spec
        if stagger_s > 0.0 and idx > 0:
            time.sleep(idx * stagger_s)
        res = _post_chat(
            url,
            model,
            spec["prompt"],
            max_tokens=max_tokens,
            temperature=spec["temperature"],
            top_p=spec["top_p"],
            seed=spec["seed"],
        )
        return {**spec, **res}

    if concurrency <= 1:
        return [_one((i, s)) for i, s in enumerate(specs)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(_one, enumerate(specs)))


def collect_all(url: str, model: str, max_tokens: int, seed: int) -> dict[str, Any]:
    # Warmup
    _post_chat(url, model, "Hello", max_tokens=4, temperature=0.0, top_p=1.0, seed=seed)

    suite: dict[str, Any] = {
        "meta": {"url": url, "model": model, "max_tokens": max_tokens, "seed": seed},
        "cases": {},
    }

    # 1. Control path: T=1.0, top_p=0.95 (10 prompts at C=1, plus 4 prompts concurrent at C=4)
    ctrl_specs_c1 = [
        {"id": pid, "prompt": text, "temperature": 1.0, "top_p": 0.95, "seed": seed}
        for pid, text in PROMPTS
    ]
    print("[collect] ctrl_c1 (10 prompts, T=1.0, top_p=0.95)...", flush=True)
    suite["cases"]["ctrl_c1"] = _run_suite_case(
        url, model, ctrl_specs_c1, concurrency=1, max_tokens=max_tokens
    )

    ctrl_specs_c4 = ctrl_specs_c1[:4]
    print("[collect] ctrl_c4 (4 prompts staggered-prefill concurrent C=4 decode, T=1.0, top_p=0.95)...", flush=True)
    suite["cases"]["ctrl_c4"] = _run_suite_case(
        url, model, ctrl_specs_c4, concurrency=4, max_tokens=max_tokens, stagger_s=0.25
    )

    # 2. Shard-local temperature-only path: T=0.6, top_p=1.0 (10 prompts C=1, 4 prompts C=4)
    shard_specs_c1 = [
        {"id": pid, "prompt": text, "temperature": 0.6, "top_p": 1.0, "seed": seed}
        for pid, text in PROMPTS
    ]
    print("[collect] shard_c1 (10 prompts, T=0.6, top_p=1.0)...", flush=True)
    suite["cases"]["shard_c1"] = _run_suite_case(
        url, model, shard_specs_c1, concurrency=1, max_tokens=max_tokens
    )

    shard_specs_c4 = shard_specs_c1[:4]
    print("[collect] shard_c4 (4 prompts staggered-prefill concurrent C=4 decode, T=0.6, top_p=1.0)...", flush=True)
    suite["cases"]["shard_c4"] = _run_suite_case(
        url, model, shard_specs_c4, concurrency=4, max_tokens=max_tokens, stagger_s=0.25
    )

    # 3. Mixed batch (C=4): 2x greedy (T=0) + 1x (T=0.6, top_p=1.0) + 1x (T=1.0, top_p=0.95)
    mixed_specs = [
        {"id": PROMPTS[0][0], "prompt": PROMPTS[0][1], "temperature": 0.0, "top_p": 1.0, "seed": seed},
        {"id": PROMPTS[4][0], "prompt": PROMPTS[4][1], "temperature": 0.0, "top_p": 1.0, "seed": seed},
        {"id": PROMPTS[7][0], "prompt": PROMPTS[7][1], "temperature": 0.6, "top_p": 1.0, "seed": seed},
        {"id": PROMPTS[8][0], "prompt": PROMPTS[8][1], "temperature": 1.0, "top_p": 0.95, "seed": seed},
    ]
    print("[collect] mixed_c4 (2x T=0 + 1x T=0.6/p1.0 + 1x T=1.0/p0.95)...", flush=True)
    suite["cases"]["mixed_c4"] = _run_suite_case(
        url, model, mixed_specs, concurrency=4, max_tokens=max_tokens, stagger_s=0.25
    )
    return suite


def compare_suites(ref: dict[str, Any], cand: dict[str, Any]) -> bool:
    all_ok = True
    # Compare ctrl_c4/shard_c4 against solo-prefill ctrl_c1/shard_c1 reference
    # so concurrent prefill (M > 64 DeepGEMM) jitter cannot cause false failures.
    ref_lookup = {
        "ctrl_c1": {r["id"]: r for r in ref["cases"]["ctrl_c1"]},
        "ctrl_c4": {r["id"]: r for r in ref["cases"]["ctrl_c1"]},
        "shard_c1": {r["id"]: r for r in ref["cases"]["shard_c1"]},
        "shard_c4": {r["id"]: r for r in ref["cases"]["shard_c1"]},
        "mixed_c4": {r["id"]: r for r in ref["cases"]["mixed_c4"]},
    }
    for case_name, ref_rows in ref["cases"].items():
        cand_rows = cand["cases"].get(case_name, [])
        rmap = ref_lookup.get(case_name, {r["id"]: r for r in ref_rows})
        exact = 0
        mismatches = []
        for c in cand_rows:
            r = rmap[c["id"]]
            if r["content"] == c["content"] and r["finish_reason"] == c["finish_reason"]:
                exact += 1
            else:
                all_ok = False
                pos = 0
                for a, b in zip(r["content"], c["content"]):
                    if a != b:
                        break
                    pos += 1
                mismatches.append(
                    {
                        "id": r["id"],
                        "first_diff_char": pos,
                        "ref_snippet": r["content"][max(0, pos - 20) : pos + 40],
                        "cand_snippet": c["content"][max(0, pos - 20) : pos + 40],
                        "ref_len": len(r["content"]),
                        "cand_len": len(c["content"]),
                    }
                )
        status = "PASS" if not mismatches and len(ref_rows) == len(cand_rows) else "FAIL"
        print(f"  [{status}] {case_name:10s}: {exact}/{len(ref_rows)} exact", flush=True)
        for m in mismatches:
            print(
                f"      DIFF {m['id']} @ char {m['first_diff_char']}: "
                f"ref={m['ref_snippet']!r} vs cand={m['cand_snippet']!r}",
                flush=True,
            )
    # Also cross-check C=1 vs C=4 batch invariance within candidate itself
    for base, batch in (("ctrl_c1", "ctrl_c4"), ("shard_c1", "shard_c4")):
        c1_map = {r["id"]: r["content"] for r in cand["cases"].get(base, [])}
        b_rows = cand["cases"].get(batch, [])
        inv = sum(1 for r in b_rows if c1_map.get(r["id"]) == r["content"])
        if inv != len(b_rows):
            all_ok = False
        print(f"  [{'PASS' if inv == len(b_rows) else 'FAIL'}] {base}=={batch} batch invariance: {inv}/{len(b_rows)}", flush=True)
    return all_ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify fixed-seed token parity for Gumbel-Max coupled spec decode.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Collect reference outputs (e.g. from NO_SPEC=1)")
    p_col.add_argument("--url", default="http://127.0.0.1:8100")
    p_col.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    p_col.add_argument("--max-tokens", type=int, default=256)
    p_col.add_argument("--seed", type=int, default=42)
    p_col.add_argument("--out", required=True)

    p_cmp = sub.add_parser("compare", help="Collect from candidate server and compare against reference JSON")
    p_cmp.add_argument("--url", default="http://127.0.0.1:8100")
    p_cmp.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--max-tokens", type=int, default=256)
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--out", default="")

    args = ap.parse_args()
    if args.cmd == "collect":
        data = collect_all(args.url, args.model, args.max_tokens, args.seed)
        Path(args.out).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        print(f"Saved reference to {args.out}")
        return 0

    ref = json.loads(Path(args.ref).read_text())
    cand = collect_all(args.url, args.model, args.max_tokens, args.seed)
    if args.out:
        Path(args.out).write_text(json.dumps(cand, indent=2, ensure_ascii=False) + "\n")
    ok = compare_suites(ref, cand)
    print(f"OVERALL_GUMBEL_COUPLE_EXACT={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
