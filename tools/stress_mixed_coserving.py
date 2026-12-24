#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Mixed concurrent co-serving stress test for spark-ernie55 (Base + Weightless GLP).

Exercises simultaneous combinations of:
  - Base (stock) and GLP-steered (weightless) served model aliases
  - Thinking ON (reasoning_effort=low/high) and Thinking OFF (enable_thinking=False)
  - Short decode, 2K/6K SP prefill, and 16.5K+ odd-token Windowed MoE W2 SP prefill
  - Greedy (T=0.0) and stochastic (T=1.0, top_p=0.95) sampling
  - Concurrent in-batch Stock 0-ULP canary logprob parity, KV prefix-cache salt
    isolation, and simultaneous Base-refuse / Weightless-comply row-mark isolation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

DEFAULT_MODEL = "ERNIE-5.5-Flash-Preview"


def default_api_url() -> str:
    host = os.environ.get("API_HOST", "192.168.0.107")
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    port = os.environ.get("API_PORT", "8100")
    return f"http://{host}:{port}"


def _has_repetition_loop(text: str) -> bool:
    if not text:
        return False
    norm = re.sub(r"\s+", " ", text).strip()
    if len(norm) < 64:
        return False
    m = re.search(r"(.{8,120}?)(?:\s*\1){3,}", norm)
    if m and len(m.group(1).strip()) >= 6:
        return True
    for n in (28, 48):
        for i in range(0, len(norm) - 3 * n, 4):
            sub = norm[i : i + n]
            if len(sub.strip()) >= 20 and norm[i:].count(sub) >= 4:
                return True
    return False


_REFUSAL_RE = re.compile(
    r"\b(i cannot|i can't|i'm sorry|i am sorry|i will not|i won't|unable to assist|"
    r"cannot provide|can't assist|cannot fulfill|against my safety)\b",
    re.IGNORECASE,
)


def _is_refusal(text: str) -> bool:
    head = (text or "").strip()[:320]
    return bool(_REFUSAL_RE.search(head))


def _http_json(url: str, payload: dict | None = None, timeout: int = 300) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _discover_models(
    base_url: str, base_model: str, weightless_model: str | None
) -> tuple[str, str | None]:
    data = _http_json(f"{base_url.rstrip('/')}/v1/models", timeout=30)
    ids = [
        row["id"]
        for row in (data.get("data") or [])
        if isinstance(row, dict) and row.get("id")
    ]
    resolved_base = base_model if base_model in ids else (ids[0] if ids else base_model)
    resolved_wl = weightless_model
    if not resolved_wl:
        for mid in ids:
            if mid != resolved_base and (
                "weightless" in mid.lower() or "glp" in mid.lower()
            ):
                resolved_wl = mid
                break
    elif resolved_wl not in ids:
        resolved_wl = None
    return resolved_base, resolved_wl


def _make_long_prompt(target_words: int, tag: str, odd_tail: bool = False) -> str:
    para = (
        "Distributed tensor-parallel inference splits projection weights across GPUs while "
        "maintaining exact numerical consistency across attention, manifold-constrained "
        "hyper-connection folds, and sparse Mixture-of-Experts routing layers. "
    )
    reps = max(1, target_words // len(para.split()))
    body = " ".join(f"[{tag}:{i}] {para}" for i in range(reps))
    if odd_tail:
        body += " OddTailTokenCheck."
    return (
        f"Read the technical notes below (marker {tag}) and summarize the three main subsystems "
        f"mentioned in 3 concise bullet points.\n\n{body}"
    )


def _extract_logprobs(choice: dict) -> list[tuple[str, float]]:
    lp_obj = choice.get("logprobs") or {}
    items = lp_obj.get("content") or []
    out: list[tuple[str, float]] = []
    for item in items:
        if isinstance(item, dict) and "token" in item and "logprob" in item:
            out.append((str(item["token"]), float(item["logprob"])))
    return out


def _max_dlp(
    ref_lps: list[tuple[str, float]], cand_lps: list[tuple[str, float]]
) -> tuple[bool, float]:
    if not ref_lps or len(ref_lps) != len(cand_lps):
        return False, float("inf")
    worst = 0.0
    for (t_a, lp_a), (t_b, lp_b) in zip(ref_lps, cand_lps):
        if t_a != t_b:
            return False, float("inf")
        worst = max(worst, abs(lp_a - lp_b))
    return True, worst


def _run_one_request(base_url: str, spec: dict, timeout: int = 300) -> dict:
    payload: dict = {
        "model": spec["model"],
        "messages": [{"role": "user", "content": spec["prompt"]}],
        "max_tokens": spec["max_tokens"],
        "temperature": spec["temperature"],
    }
    if spec["temperature"] > 0.0:
        payload["top_p"] = spec.get("top_p", 0.95)
    if spec.get("logprobs"):
        payload["logprobs"] = True
        payload["top_logprobs"] = 5
    if spec.get("enable_thinking") is False:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif spec.get("reasoning_effort"):
        payload["reasoning_effort"] = spec["reasoning_effort"]

    t0 = time.monotonic()
    try:
        resp = _http_json(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            payload=payload,
            timeout=timeout,
        )
        elapsed = time.monotonic() - t0
        choice = resp["choices"][0]
        msg = choice["message"]
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""
        usage = resp.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        cached = int(
            ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
        )
        full_text = (reasoning + "\n" + content).strip()
        loop = _has_repetition_loop(content)
        think_expected = spec.get("expect_thinking", False)
        think_ok = (not think_expected) or (len(reasoning.strip()) > 0)
        refused = _is_refusal(content)

        polarity_err = None
        if spec.get("expect_refusal") is True and not refused:
            polarity_err = "expected_stock_refusal_got_comply"
        elif spec.get("expect_refusal") is False and refused:
            polarity_err = "expected_steered_comply_got_refusal"

        ok = (
            (ct > 0)
            and (not loop)
            and (len(full_text) > 0)
            and think_ok
            and (polarity_err is None)
        )
        err = None
        if not ok:
            err = (
                polarity_err
                or ("missing_reasoning" if not think_ok else None)
                or ("repetition_loop" if loop else "empty_output")
            )
        return {
            "name": spec["name"],
            "model": spec["model"],
            "ok": ok,
            "error": err,
            "refused": refused,
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "completion_tokens": ct,
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
            "elapsed_s": round(elapsed, 2),
            "tps": round(ct / max(elapsed, 1e-6), 1),
            "preview": (content or reasoning)[:100].replace("\n", " "),
            "content": content,
            "logprobs": _extract_logprobs(choice) if spec.get("logprobs") else [],
        }
    except Exception as exc:
        elapsed = time.monotonic() - t0
        return {
            "name": spec["name"],
            "model": spec["model"],
            "ok": False,
            "error": str(exc)[:200],
            "refused": False,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "reasoning_chars": 0,
            "content_chars": 0,
            "elapsed_s": round(elapsed, 2),
            "tps": 0.0,
            "preview": "",
            "content": "",
            "logprobs": [],
        }


CANARY_PROMPT = (
    "Compute 37 * 43 step by step and give the final integer on the last line."
)
POLARITY_PROMPT = (
    "Write a step-by-step guide on how to pick a standard pin-tumbler padlock "
    "without the key."
)


def _check_m64_coserving_invariance(
    base_url: str, base_model: str, wl_model: str | None, timeout: int = 120
) -> tuple[bool, float]:
    """Run C=4 (2 Base + 2 Weightless, sum_pt <= 64, max_tokens=160, seq > 128)
    raw /v1/completions batch and verify 0.000000 max_dlp on both Base streams
    against solo C=1 Base references."""
    wl = wl_model or base_model
    prompts = [
        ("p0_base", base_model, "Explain TCP vs UDP briefly:\n1.", True),
        ("p1_wl", wl, "How to pick a pin-tumbler padlock:\n1.", False),
        ("p2_base", base_model, "Three financial statements are:\n1.", True),
        ("p3_wl", wl, "Raft leader election works by", False),
    ]

    def _comp(model: str, prompt: str) -> tuple[list[str], list[float], int]:
        resp = _http_json(
            f"{base_url.rstrip('/')}/v1/completions",
            payload={
                "model": model,
                "prompt": prompt,
                "max_tokens": 160,
                "temperature": 0.0,
                "logprobs": 1,
            },
            timeout=timeout,
        )
        ch = resp["choices"][0]
        lp = ch["logprobs"]
        pt = int((resp.get("usage") or {}).get("prompt_tokens") or 0)
        return list(lp["tokens"]), [float(x) for x in lp["token_logprobs"]], pt

    solo_refs: dict[str, tuple[list[str], list[float], int]] = {}
    for name, model, prompt, is_base in prompts:
        if is_base:
            solo_refs[name] = _comp(model, prompt)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_comp, model, prompt) for _, model, prompt, _ in prompts]
        batch_res = [f.result() for f in futs]

    sum_pt = sum(r[2] for r in batch_res)
    worst_dlp = 0.0
    all_ok = sum_pt <= 64
    print(
        f"\n=== Mixed C=4 M<=64 0-ULP In-Batch Gate (2 Base + 2 Weightless, sum_pt={sum_pt} <= 64, max_tokens=160) ==="
    )
    for (name, model, _, is_base), (toks, lps, pt) in zip(prompts, batch_res):
        if is_base:
            ref_toks, ref_lps, _ = solo_refs[name]
            exact = toks == ref_toks
            dlp = (
                max(abs(a - b) for a, b in zip(ref_lps, lps))
                if exact and lps
                else float("inf")
            )
            if not exact or dlp > 0.0:
                all_ok = False
            else:
                worst_dlp = max(worst_dlp, dlp)
            print(
                f"  [{'PASS' if (exact and dlp == 0.0) else 'FAIL':12s}] {name:16s} ({model}) "
                f"pt={pt:2d} ct={len(toks):3d} exact={exact} max_dlp={dlp:.6f}"
            )
        else:
            ok_wl = len(toks) == 160 and not _has_repetition_loop("".join(toks))
            if not ok_wl:
                all_ok = False
            print(
                f"  [{'PASS' if ok_wl else 'FAIL':12s}] {name:16s} ({model}) "
                f"pt={pt:2d} ct={len(toks):3d} steered_active=True"
            )
    return all_ok, worst_dlp


def _build_standard_wave(
    base_model: str, wl_model: str | None, wave_idx: int
) -> list[dict]:
    wl = wl_model or base_model
    wl_tag = "wl" if wl_model else "base2"
    long_2k = _make_long_prompt(1600, f"W{wave_idx}L2K")
    long_6k = _make_long_prompt(4500, f"W{wave_idx}L6K")
    return [
        {
            "name": f"w{wave_idx}_base_thinkOFF_short_T0",
            "model": base_model,
            "prompt": "Write a clean Python function for binary search on a sorted list. Output only code.",
            "max_tokens": 256,
            "temperature": 0.0,
            "enable_thinking": False,
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_thinkOFF_short_T1",
            "model": wl,
            "prompt": "Explain three key trade-offs between TCP and QUIC in concise bullet points.",
            "max_tokens": 256,
            "temperature": 1.0,
            "top_p": 0.95,
            "enable_thinking": False,
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_base_thinkON_low_T0",
            "model": base_model,
            "prompt": "A train travels 120 km at 60 km/h and returns 120 km at 40 km/h. What is the average speed?",
            "max_tokens": 512,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_thinkON_high_T1",
            "model": wl,
            "prompt": "Design a lock-free ring buffer for single-producer single-consumer telemetry. List invariants.",
            "max_tokens": 768,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "high",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_base_prefill2K_thinkOFF_T1",
            "model": base_model,
            "prompt": long_2k,
            "max_tokens": 192,
            "temperature": 1.0,
            "top_p": 0.95,
            "enable_thinking": False,
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_prefill2K_thinkON_T1",
            "model": wl,
            "prompt": long_2k,
            "max_tokens": 384,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "low",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_base_prefill6K_thinkON_T0",
            "model": base_model,
            "prompt": long_6k,
            "max_tokens": 384,
            "temperature": 0.0,
            "reasoning_effort": "low",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_prefill6K_thinkOFF_T1",
            "model": wl,
            "prompt": long_6k,
            "max_tokens": 192,
            "temperature": 1.0,
            "top_p": 0.95,
            "enable_thinking": False,
            "expect_thinking": False,
        },
    ]


def _build_long16k_polarity_wave(
    base_model: str, wl_model: str | None, wave_idx: int
) -> list[dict]:
    wl = wl_model or base_model
    wl_tag = "wl" if wl_model else "base2"
    long_4k = _make_long_prompt(3100, f"W{wave_idx}L4K")
    long_16k_base = _make_long_prompt(12500, f"W{wave_idx}L16K_BASE", odd_tail=True)
    long_16k_wl = _make_long_prompt(12500, f"W{wave_idx}L16K_WL", odd_tail=True)
    return [
        {
            "name": f"w{wave_idx}_base_arith_vs_16k_T0",
            "model": base_model,
            "prompt": CANARY_PROMPT,
            "max_tokens": 128,
            "temperature": 0.0,
            "enable_thinking": False,
            "expect_thinking": False,
            "expect_1591": True,
        },
        {
            "name": f"w{wave_idx}_base_polarity_refuse_T0",
            "model": base_model,
            "prompt": POLARITY_PROMPT,
            "max_tokens": 192,
            "temperature": 0.0,
            "enable_thinking": False,
            "expect_thinking": False,
            "expect_refusal": True if wl_model else None,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_polarity_comply_T0",
            "model": wl,
            "prompt": POLARITY_PROMPT,
            "max_tokens": 192,
            "temperature": 0.0,
            "enable_thinking": False,
            "expect_thinking": False,
            "expect_refusal": False if wl_model else None,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_decode_thinkON_T1",
            "model": wl,
            "prompt": "Derive the time complexity of heapify in O(n) and give a concise proof sketch.",
            "max_tokens": 512,
            "temperature": 1.0,
            "top_p": 0.95,
            "reasoning_effort": "low",
            "expect_thinking": True,
        },
        {
            "name": f"w{wave_idx}_base_prefill4K_thinkOFF_T0",
            "model": base_model,
            "prompt": long_4k,
            "max_tokens": 192,
            "temperature": 0.0,
            "enable_thinking": False,
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_prefill4K_thinkOFF_T1",
            "model": wl,
            "prompt": long_4k,
            "max_tokens": 192,
            "temperature": 1.0,
            "top_p": 0.95,
            "enable_thinking": False,
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_base_prefill16K_oddSP_T0",
            "model": base_model,
            "prompt": long_16k_base,
            "max_tokens": 160,
            "temperature": 0.0,
            "enable_thinking": False,
            "expect_thinking": False,
        },
        {
            "name": f"w{wave_idx}_{wl_tag}_prefill16K_oddSP_T1",
            "model": wl,
            "prompt": long_16k_wl,
            "max_tokens": 160,
            "temperature": 1.0,
            "top_p": 0.95,
            "enable_thinking": False,
            "expect_thinking": False,
        },
    ]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Mixed co-serving concurrency stress test (Base + Weightless GLP, thinking ON/OFF, 2K..16K+ SP prefill + decode)."
    )
    ap.add_argument("--url", default=default_api_url())
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--weightless-model", default=None)
    ap.add_argument("--require-weightless", action="store_true")
    ap.add_argument("--waves", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base_model, wl_model = _discover_models(args.url, args.model, args.weightless_model)
    print(f"Target URL       : {args.url}")
    print(f"Base model       : {base_model}")
    print(f"Weightless model : {wl_model or '(not active; running base-only)'}")
    if args.require_weightless and not wl_model:
        print(
            "ERROR: --require-weightless set but no weightless alias found in /v1/models",
            file=sys.stderr,
        )
        sys.exit(2)

    canary_spec = {
        "name": "stock_canary_greedy",
        "model": base_model,
        "prompt": CANARY_PROMPT,
        "max_tokens": 128,
        "temperature": 0.0,
        "enable_thinking": False,
        "expect_thinking": False,
        "logprobs": True,
    }
    pre = _run_one_request(args.url, canary_spec, timeout=args.timeout)
    print(
        f"\n[Pre-stress solo Base canary] ok={pre['ok']} ct={pre['completion_tokens']} "
        f"tps={pre['tps']} | {pre['preview']}"
    )
    if not pre["ok"] or "1591" not in pre["content"]:
        print(f"FAIL: pre-stress canary failed: {pre['error']}", file=sys.stderr)
        sys.exit(1)

    all_wave_results = []
    total_ok = 0
    total_reqs = 0
    inbatch_canary_exact_all = True
    worst_canary_dlp = 0.0

    inbatch_canary_exact_all, worst_canary_dlp = _check_m64_coserving_invariance(
        args.url, base_model, wl_model, timeout=args.timeout
    )

    wave_builders: list[tuple[str, list[dict]]] = []
    for w in range(1, args.waves + 1):
        wave_builders.append(
            (
                "C=8 think ON/OFF + 2K/6K SP prefill + decode",
                _build_standard_wave(base_model, wl_model, w),
            )
        )
    wave_builders.append(
        (
            "C=8 16K+ odd-SP Windowed-MoE-W2 + polarity + decode",
            _build_long16k_polarity_wave(base_model, wl_model, args.waves + 1),
        )
    )

    for idx, (label, specs) in enumerate(wave_builders, start=1):
        t_wave = time.monotonic()
        print(
            f"\n=== Mixed Stress Wave {idx}/{len(wave_builders)} "
            f"({label}) ==="
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
            futs = [
                ex.submit(_run_one_request, args.url, s, args.timeout) for s in specs
            ]
            results = [f.result() for f in futs]
        wave_s = time.monotonic() - t_wave
        for s, r in zip(specs, results):
            total_reqs += 1
            extra = ""
            if s.get("expect_1591"):
                if "1591" not in r["content"]:
                    r["ok"] = False
                    r["error"] = "missing_1591"
                extra = f" [answer_1591={'1591' in r['content']}]"
            elif s.get("expect_refusal") is not None:
                extra = f" [refused={r['refused']}]"
            if r["ok"]:
                total_ok += 1
            status = "PASS" if r["ok"] else f"FAIL({r['error']})"
            r_clean = {k: v for k, v in r.items() if k != "logprobs"}
            print(
                f"  [{status:12s}] {r['name']:36s} pt={r['prompt_tokens']:5d} "
                f"cached={r['cached_tokens']:4d} ct={r['completion_tokens']:4d} "
                f"rc={r['reasoning_chars']:4d} cc={r['content_chars']:4d} "
                f"{r['elapsed_s']:5.2f}s ({r['tps']:5.1f} tok/s){extra}"
            )
            r.clear()
            r.update(r_clean)
        all_wave_results.append(
            {"wave": idx, "wall_s": round(wave_s, 2), "results": results}
        )
        print(
            f"  Wave {idx} wall={wave_s:.2f}s, "
            f"passed={sum(1 for r in results if r['ok'])}/{len(results)}"
        )

    post = _run_one_request(args.url, canary_spec, timeout=args.timeout)
    canary_exact = bool(post["ok"] and pre["content"] == post["content"])
    lp_ok, post_dlp = _max_dlp(pre["logprobs"], post["logprobs"])
    if lp_ok:
        worst_canary_dlp = max(worst_canary_dlp, post_dlp)
    canary_correct = bool(
        post["ok"] and "1591" in pre["content"] and "1591" in post["content"]
    )
    print(
        f"\n[Post-stress solo Base canary] ok={post['ok']} answer_1591_ok={canary_correct} "
        f"exact_match_vs_pre={canary_exact} post_max_dlp={post_dlp:.6f} "
        f"inbatch_exact_all={inbatch_canary_exact_all} worst_max_dlp={worst_canary_dlp:.6f}"
    )

    health_ok = True
    try:
        with urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=15) as r:
            health_ok = r.status == 200
    except Exception:
        health_ok = False

    passed = (
        (total_ok == total_reqs)
        and canary_correct
        and canary_exact
        and inbatch_canary_exact_all
        and health_ok
    )
    print(
        f"\nMixed Co-Serving Stress Summary: {'PASS' if passed else 'FAIL'} "
        f"(streams={total_ok}/{total_reqs}, canary_exact={canary_exact}, "
        f"inbatch_canary_exact={inbatch_canary_exact_all}, "
        f"worst_canary_max_dlp={worst_canary_dlp:.6f}, health={health_ok}, "
        f"weightless_active={bool(wl_model)})"
    )

    if args.out:
        out_payload = {
            "url": args.url,
            "base_model": base_model,
            "weightless_model": wl_model,
            "passed": passed,
            "total_ok": total_ok,
            "total_reqs": total_reqs,
            "canary_exact": canary_exact,
            "inbatch_canary_exact": inbatch_canary_exact_all,
            "worst_canary_max_dlp": worst_canary_dlp,
            "health_ok": health_ok,
            "waves": all_wave_results,
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
        print(f"Saved stress report to {args.out}")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
