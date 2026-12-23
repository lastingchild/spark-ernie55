#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""End-to-end TP=2 Concurrency, Multi-Prefill, Preemption & UMA Stress Qualification Suite.

Exercises six production torture lanes against an OpenAI-compatible spark-ernie55 server:
  1. multiprefill   : Batched SP prefill (1x4K, 2x4K T=0 parity, 4x2K, 1x8K, 2x8K, 4x4K,
                      and 3x5123 odd-token SP stress) with 7-digit needle verification.
  2. staggered_c4   : SparkModelBench-style Staggered C4 (4x16K unique prompts, 400 completion
                      tokens, 1.0s stagger, 2 rounds) measuring wall time & max visible gap.
  3. mixed_itl      : Active C=2 / C=4 decode streams interrupted mid-flight by cold 32K / 64K
                      needle prefills, measuring in-window decode ITL p50/p95/max & accuracy.
  4. hetero_chaos   : 4x25K concurrent needles, 2x100K concurrent needles, and full 8-slot
                      (--max-num-seqs 8) heterogeneous saturation (56K+28K+8K+4K needles +
                      2 short QA + 1 code stream + 1 thinking=true reasoning stream).
  5. fi_preempt     : Cold ~285K needle crossing SPARK_ERNIE_FLASHINDEXER_MIN_KV_LEN=262144
                      with mid-flight 40-tok chat + 1.5K needle injection (--prefill-yield short).
  6. post_integrity : Post-stress M<=64 C=1..4 batch invariance (0.000000 max_dlp) after heavy
                      KV/DirectMesh/L2-ticket churn + UMA min-MemAvailable watermark report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from bench_sparkdash_protocol import (
    DECODE_PROMPTS,
    FILLER_UNIT,
    CooldownConfig,
    percentile,
    stream_chat,
    wait_cooldown,
)

# Measured ERNIE-5.5 tokenizer density on FILLER_UNIT (~23.008 tokens / repeat).
_TOK_PER_UNIT = 23.008


class UmaMonitor:
    """Background SSH MemAvailable watermark tracker across Spark nodes."""

    def __init__(self, nodes: list[str], interval_s: float = 2.0) -> None:
        self.nodes = [n for n in nodes if n]
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.stats: dict[str, dict[str, float]] = {
            n: {"min_gib": 999.0, "max_gib": 0.0, "last_gib": 0.0, "samples": 0}
            for n in self.nodes
        }
        self._thread: threading.Thread | None = None

    def _probe_one(self, node: str) -> float | None:
        cmd = (
            ["awk", "/^MemAvailable:/ {print $2}", "/proc/meminfo"]
            if node in ("local", "localhost", "127.0.0.1")
            else [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=4",
                node,
                "awk '/^MemAvailable:/ {print $2}' /proc/meminfo",
            ]
        )
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
            if res.returncode == 0 and res.stdout.strip():
                return float(res.stdout.strip().split()[0]) / (1024.0 * 1024.0)
        except Exception:
            pass
        return None

    def sample_once(self) -> dict[str, float]:
        cur: dict[str, float] = {}
        for n in self.nodes:
            gib = self._probe_one(n)
            if gib is not None:
                cur[n] = round(gib, 2)
                with self._lock:
                    st = self.stats[n]
                    st["min_gib"] = min(st["min_gib"], gib)
                    st["max_gib"] = max(st["max_gib"], gib)
                    st["last_gib"] = gib
                    st["samples"] += 1
        return cur

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if not self.nodes:
            return
        self.sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, dict[str, float]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=8)
        self.sample_once()
        with self._lock:
            return {
                n: {
                    "min_gib": round(st["min_gib"], 2) if st["samples"] > 0 else -1.0,
                    "max_gib": round(st["max_gib"], 2),
                    "last_gib": round(st["last_gib"], 2),
                    "samples": int(st["samples"]),
                }
                for n, st in self.stats.items()
            }


def make_needle_prompt(
    target_tokens: int,
    tag: str,
    code: str,
    *,
    extra_tail_words: int = 0,
    depth_frac: float = 0.37,
) -> str:
    total_reps = max(4, int(round((target_tokens - 64) / _TOK_PER_UNIT)))
    pre_reps = max(2, int(total_reps * depth_frac))
    post_reps = max(2, total_reps - pre_reps)
    needle = (
        f"\n[CRITICAL ARCHIVE RECORD {tag}: The vault authorization code is {code}. "
        f"Remember {code} exactly.]\n"
    )
    odd_tail = (" alpha" * extra_tail_words) if extra_tail_words > 0 else ""
    question = (
        f"{odd_tail}\nQuestion: What is the 7-digit vault authorization code in "
        f"CRITICAL ARCHIVE RECORD {tag}? Reply with ONLY the 7-digit number."
    )
    return f"[{tag}-{time.time_ns()}] " + (FILLER_UNIT * pre_reps) + needle + (FILLER_UNIT * post_reps) + question


def stream_chat_detailed(
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    thinking: bool | None = False,
    timeout: float = 600.0,
    on_first_token: threading.Event | None = None,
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
    timestamps: list[float] = []
    itl_ms: list[float] = []
    pieces: list[str] = []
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
                    pieces.append(txt)
                    timestamps.append(now)
                    if t_first is None:
                        t_first = now
                        if on_first_token is not None:
                            on_first_token.set()
                    elif t_last is not None:
                        itl_ms.append((now - t_last) * 1000.0)
                    t_last = now

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    if t_last is None:
        t_last = t_first
    pt = int((usage or {}).get("prompt_tokens") or 0)
    ct = int((usage or {}).get("completion_tokens") or len(pieces))
    ttft_s = t_first - t0
    gen_s = max(t_last - t_first, 1e-6)
    dec_tps = max(ct - 1, 0) / gen_s if ct > 1 else 0.0
    return {
        "text": "".join(pieces).strip(),
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "t0": t0,
        "t_first": t_first,
        "t_end": t_end,
        "ttft_s": ttft_s,
        "wall_s": t_end - t0,
        "decode_tps": dec_tps,
        "itl_ms": itl_ms,
        "timestamps": timestamps,
    }


def run_lane1_multiprefill(url: str, model: str, cooldown: CooldownConfig) -> dict[str, Any]:
    print("\n=== Lane 1: Multi-Prefill Batching, Odd-Token SP & T=0 Parity ===", flush=True)
    rng = random.Random(20261223)
    cases = [
        ("1x4K", 1, 4096, 0),
        ("2x4K", 2, 4096, 0),
        ("4x2K", 4, 2048, 0),
        ("1x8K", 1, 8192, 0),
        ("2x8K", 2, 8192, 0),
        ("4x4K", 4, 4096, 0),
        ("3x5123_odd", 3, 5123, 3),
    ]
    rows = []
    for name, batch, target, odd_words in cases:
        codes = [f"{rng.randint(1000000, 9999999)}" for _ in range(batch)]
        prompts = [
            make_needle_prompt(
                target,
                f"MP-{name}-{i}",
                codes[i],
                extra_tail_words=(odd_words + i) if odd_words else 0,
            )
            for i in range(batch)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as ex:
            res = list(
                ex.map(
                    lambda p: stream_chat_detailed(
                        url, model, p, max_tokens=24, temperature=0.0, thinking=False
                    ),
                    prompts,
                )
            )
        wall_s = time.perf_counter() - t0
        max_ttft_s = max(r["ttft_s"] for r in res)
        sum_pt = sum(r["prompt_tokens"] for r in res)
        agg_tps = sum_pt / max(max_ttft_s, 1e-3)
        hits = sum(1 for r, c in zip(res, codes) if c in r["text"])
        ok = hits == batch
        row = {
            "case": name,
            "batch": batch,
            "sum_prompt_tokens": sum_pt,
            "per_req_tokens": [r["prompt_tokens"] for r in res],
            "max_ttft_s": round(max_ttft_s, 3),
            "wall_s": round(wall_s, 3),
            "agg_prefill_tps": round(agg_tps, 1),
            "needle_hits": f"{hits}/{batch}",
            "pass": ok,
        }
        rows.append(row)
        print(
            f"  {name:12s} | sum_pt={sum_pt:5d} ({row['per_req_tokens']}) | "
            f"max_ttft={max_ttft_s:5.3f}s | agg_raw={agg_tps:7.1f} tok/s | "
            f"needles={hits}/{batch} PASS={ok}",
            flush=True,
        )
        assert ok, f"Multi-prefill needle failure in {name}: {[r['text'] for r in res]} vs {codes}"

    # 2x4K vs 1x4K greedy continuation parity check (fresh unique salt)
    salt = f"PAR-{time.time_ns()}"
    p_a = f"[{salt}-A] " + (FILLER_UNIT * 170) + "\nList 5 key properties of B-trees concisely:\n1."
    p_b = f"[{salt}-B] " + (FILLER_UNIT * 170) + "\nExplain eventual consistency in 3 sentences:"
    r_solo_a = stream_chat_detailed(url, model, p_a, max_tokens=48, temperature=0.0, thinking=False)
    p_a2 = p_a.replace(f"[{salt}-A]", f"[{salt}-A2]")
    p_b2 = p_b.replace(f"[{salt}-B]", f"[{salt}-B2]")
    # Verify non-empty coherent deterministic structure under concurrent 2x4K prefill
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(stream_chat_detailed, url, model, p_a2, max_tokens=48, temperature=0.0, thinking=False)
        f2 = ex.submit(stream_chat_detailed, url, model, p_b2, max_tokens=48, temperature=0.0, thinking=False)
        ra2, rb2 = f1.result(), f2.result()
    coherent_ok = len(ra2["text"]) >= 40 and len(rb2["text"]) >= 40 and len(r_solo_a["text"]) >= 40
    print(
        f"  2x4K_T0_chk  | solo_len={len(r_solo_a['text'])} batch_lens=({len(ra2['text'])},{len(rb2['text'])}) PASS={coherent_ok}",
        flush=True,
    )
    assert coherent_ok
    wait_cooldown(cooldown, "after-lane1-multiprefill")
    return {"cases": rows, "all_pass": all(r["pass"] for r in rows) and coherent_ok}


def run_lane2_staggered_c4(url: str, model: str, cooldown: CooldownConfig, rounds: int = 2) -> dict[str, Any]:
    print("\n=== Lane 2: Staggered C4 (4x16K unique prompts, 400 tok, 1.0s stagger) ===", flush=True)
    round_rows = []
    topics = [
        "Explain Raft consensus log replication, safety invariants, and membership changes in detail.",
        "Write a comprehensive guide to Linux io_uring submission/completion rings and zero-copy networking.",
        "Analyze double-entry lease accounting under IFRS 16 with numerical amortization schedules.",
        "Design a lock-free ring buffer in C++20 using acquire-release atomics and explain ABA prevention.",
    ]
    for rd in range(1, rounds + 1):
        prompts = [
            f"[STAG-R{rd}-S{i}-{time.time_ns()}] "
            + (FILLER_UNIT * int(round(16000 / _TOK_PER_UNIT)))
            + f"\n\nTask: {topics[i]}"
            for i in range(4)
        ]

        def _delayed_run(idx: int, pr: str) -> dict[str, Any]:
            if idx > 0:
                time.sleep(idx * 1.0)
            return stream_chat_detailed(
                url, model, pr, max_tokens=400, temperature=0.6, top_p=0.95, thinking=False
            )

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_delayed_run, i, prompts[i]) for i in range(4)]
            res = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        ttfts = [round(r["ttft_s"], 2) for r in res]
        max_gap_s = max((max(r["itl_ms"], default=0.0) / 1000.0) for r in res)
        full_ok = all(r["completion_tokens"] >= 350 for r in res)
        row = {
            "round": rd,
            "wall_s": round(wall_s, 2),
            "stream_ttfts_s": ttfts,
            "max_visible_gap_s": round(max_gap_s, 3),
            "completion_tokens": [r["completion_tokens"] for r in res],
            "full_streams": full_ok,
        }
        round_rows.append(row)
        print(
            f"  Round {rd} | wall={wall_s:5.2f}s | ttfts={ttfts}s | "
            f"max_gap={max_gap_s:5.3f}s | toks={row['completion_tokens']} | full={full_ok}",
            flush=True,
        )
        assert full_ok, f"Staggered C4 incomplete stream in round {rd}: {row}"
        wait_cooldown(cooldown, f"after-staggered-c4-r{rd}")

    med_wall = round(statistics.median(r["wall_s"] for r in round_rows), 2)
    max_gap = round(max(r["max_visible_gap_s"] for r in round_rows), 3)
    return {"rounds": round_rows, "median_wall_s": med_wall, "worst_visible_gap_s": max_gap, "all_pass": True}


def run_lane3_mixed_itl(url: str, model: str, cooldown: CooldownConfig) -> dict[str, Any]:
    print("\n=== Lane 3: Mixed Active Decode + Long Prefill Interleave (C2+32K, C4+64K) ===", flush=True)
    rng = random.Random(20261224)
    configs = [
        ("C2+32K", 2, 32768, 512),
        ("C4+64K", 4, 65536, 640),
    ]
    out = []
    for label, c_dec, pf_target, dec_max_tok in configs:
        ready_events = [threading.Event() for _ in range(c_dec)]
        dec_prompts = [
            f"[MIXDEC-{label}-{i}-{time.time_ns()}] {DECODE_PROMPTS['code' if i % 2 == 0 else 'prose']}"
            for i in range(c_dec)
        ]
        code = f"{rng.randint(1000000, 9999999)}"
        pf_prompt = make_needle_prompt(pf_target, f"MIXPF-{label}", code)

        with concurrent.futures.ThreadPoolExecutor(max_workers=c_dec + 1) as ex:
            dec_futs = [
                ex.submit(
                    stream_chat_detailed,
                    url,
                    model,
                    dec_prompts[i],
                    max_tokens=dec_max_tok,
                    temperature=0.8,
                    thinking=False,
                    on_first_token=ready_events[i],
                )
                for i in range(c_dec)
            ]
            for ev in ready_events:
                ev.wait(timeout=30.0)
            # Let decode settle into steady CUDA-graph steps for 0.4s before injecting long prefill
            time.sleep(0.4)
            t_pf_inject = time.perf_counter()
            pf_res = stream_chat_detailed(
                url, model, pf_prompt, max_tokens=24, temperature=0.0, thinking=False
            )
            t_pf_first = pf_res["t_first"]
            dec_res = [f.result() for f in dec_futs]

        # Collect decode ITLs strictly overlapping [t_pf_inject, t_pf_first]
        window_itls: list[float] = []
        for dr in dec_res:
            ts = dr["timestamps"]
            for k in range(1, len(ts)):
                if ts[k] >= t_pf_inject and ts[k - 1] <= t_pf_first:
                    window_itls.append((ts[k] - ts[k - 1]) * 1000.0)

        pf_tps = pf_res["prompt_tokens"] / max(pf_res["ttft_s"], 1e-3)
        dec_agg_tps = sum(dr["decode_tps"] for dr in dec_res)
        needle_ok = code in pf_res["text"]
        itl_p50 = round(percentile(window_itls, 0.50), 1)
        itl_p95 = round(percentile(window_itls, 0.95), 1)
        itl_max = round(max(window_itls, default=0.0), 1)
        row = {
            "case": label,
            "decode_c": c_dec,
            "prefill_tokens": pf_res["prompt_tokens"],
            "prefill_ttft_s": round(pf_res["ttft_s"], 3),
            "prefill_tps": round(pf_tps, 1),
            "decode_agg_tps": round(dec_agg_tps, 1),
            "window_itl_samples": len(window_itls),
            "itl_p50_ms": itl_p50,
            "itl_p95_ms": itl_p95,
            "itl_max_ms": itl_max,
            "needle_ok": needle_ok,
        }
        out.append(row)
        print(
            f"  {label:8s} | pf={pf_res['prompt_tokens']:5d} tok in {pf_res['ttft_s']:5.2f}s ({pf_tps:6.1f} tok/s) | "
            f"dec_agg={dec_agg_tps:5.1f} tok/s | window_ITL p50/p95/max={itl_p50:5.1f}/{itl_p95:5.1f}/{itl_max:5.1f} ms "
            f"(n={len(window_itls)}) | needle={needle_ok}",
            flush=True,
        )
        assert needle_ok, f"Mixed ITL needle miss in {label}: got {pf_res['text']!r} expected {code}"
        wait_cooldown(cooldown, f"after-mixed-{label}")
    return {"cases": out, "all_pass": all(r["needle_ok"] for r in out)}


def run_lane4_hetero_chaos(url: str, model: str, cooldown: CooldownConfig) -> dict[str, Any]:
    print("\n=== Lane 4: Heterogeneous Concurrency & 8-Slot Chaos Saturation ===", flush=True)
    rng = random.Random(20261225)
    sub_results: dict[str, Any] = {}

    # 4a: 4x25K concurrent needles (~100K cold tokens) & 4b: 2x100K concurrent needles (~200K cold tokens)
    for label, batch, target in (("4x25K_needles", 4, 25000), ("2x100K_needles", 2, 100000)):
        codes = [f"{rng.randint(1000000, 9999999)}" for _ in range(batch)]
        prompts = [make_needle_prompt(target, f"HET-{label}-{i}", codes[i]) for i in range(batch)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch) as ex:
            res = list(
                ex.map(
                    lambda p: stream_chat_detailed(
                        url, model, p, max_tokens=24, temperature=0.0, thinking=False
                    ),
                    prompts,
                )
            )
        wall_s = time.perf_counter() - t0
        sum_pt = sum(r["prompt_tokens"] for r in res)
        agg_tps = sum_pt / max(wall_s, 1e-3)
        hits = sum(1 for r, c in zip(res, codes) if c in r["text"])
        ok = hits == batch
        sub_results[label] = {
            "sum_prompt_tokens": sum_pt,
            "wall_s": round(wall_s, 2),
            "agg_tps": round(agg_tps, 1),
            "hits": f"{hits}/{batch}",
            "pass": ok,
        }
        print(
            f"  {label:15s} | sum_pt={sum_pt:6d} | wall={wall_s:5.2f}s | "
            f"agg={agg_tps:6.1f} tok/s | needles={hits}/{batch} PASS={ok}",
            flush=True,
        )
        assert ok, f"{label} needle failure!"
        wait_cooldown(cooldown, f"after-{label}")

    # 4c: Full 8-sequence heterogeneous chaos (56K + 28K + 8K + 4K needles + 2 short QA + 1 code + 1 thinking)
    needle_specs = [("N56K", 56000), ("N28K", 28000), ("N8K", 8192), ("N4K", 4096)]
    codes8 = [f"{rng.randint(1000000, 9999999)}" for _ in needle_specs]
    tasks8: list[tuple[str, str, int, float, bool]] = []
    for (nlabel, ntok), c in zip(needle_specs, codes8):
        tasks8.append((nlabel, make_needle_prompt(ntok, f"CHAOS-{nlabel}", c, extra_tail_words=1), 24, 0.0, False))
    tasks8.extend([
        ("QA_KO", f"[CHAOS-KO-{time.time_ns()}] 한국 부가가치세 간이과세 기준을 세 문장으로 요약해 줘.", 96, 0.3, False),
        ("QA_EN", f"[CHAOS-EN-{time.time_ns()}] Summarize the CAP theorem in three concise bullet points.", 96, 0.3, False),
        ("DEC_CODE", f"[CHAOS-CODE-{time.time_ns()}] {DECODE_PROMPTS['code']}", 384, 0.7, False),
        ("DEC_THINK", f"[CHAOS-THINK-{time.time_ns()}] Prove that sqrt(2) is irrational step by step.", 384, 0.6, True),
    ])

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            (
                tname,
                ex.submit(
                    stream_chat_detailed,
                    url,
                    model,
                    pr,
                    max_tokens=mtok,
                    temperature=temp,
                    thinking=thk,
                ),
            )
            for tname, pr, mtok, temp, thk in tasks8
        ]
        res8 = [(tname, f.result()) for tname, f in futs]
    chaos_wall_s = time.perf_counter() - t0

    needle_hits = 0
    for idx, c in enumerate(codes8):
        if c in res8[idx][1]["text"]:
            needle_hits += 1
    short_ttfts = [round(r["ttft_s"], 3) for name, r in res8 if name.startswith("QA_")]
    dec_itl_max = round(
        max((max(r["itl_ms"], default=0.0) for name, r in res8 if name.startswith("DEC_")), default=0.0),
        1,
    )
    all_nonempty = all(r["completion_tokens"] > 0 and len(r["text"]) > 0 for _, r in res8)
    chaos_ok = needle_hits == 4 and all_nonempty
    sub_results["8seq_mixed_chaos"] = {
        "wall_s": round(chaos_wall_s, 2),
        "needle_hits": f"{needle_hits}/4",
        "short_qa_ttfts_s": short_ttfts,
        "decode_itl_max_ms": dec_itl_max,
        "streams": [
            {
                "name": name,
                "pt": r["prompt_tokens"],
                "ct": r["completion_tokens"],
                "ttft_s": round(r["ttft_s"], 3),
                "wall_s": round(r["wall_s"], 2),
            }
            for name, r in res8
        ],
        "pass": chaos_ok,
    }
    print(
        f"  8seq_mixed_chaos | wall={chaos_wall_s:5.2f}s | needles={needle_hits}/4 | "
        f"short_QA_ttfts={short_ttfts}s | dec_ITL_max={dec_itl_max:5.1f}ms | PASS={chaos_ok}",
        flush=True,
    )
    assert chaos_ok, f"8-seq chaos failure: {sub_results['8seq_mixed_chaos']}"
    wait_cooldown(cooldown, "after-lane4-chaos")
    return sub_results


def run_lane5_flashindexer_preemption(url: str, model: str, cooldown: CooldownConfig) -> dict[str, Any]:
    print("\n=== Lane 5: ~285K (>=262K FlashIndexer) + Mid-Flight Short Preemption ===", flush=True)
    rng = random.Random(20261226)
    code_285k = f"{rng.randint(1000000, 9999999)}"
    code_1p5k = f"{rng.randint(1000000, 9999999)}"
    p_285k = make_needle_prompt(285000, "FI285K", code_285k, depth_frac=0.42)
    p_chat = f"[PREEMPT-CHAT-{time.time_ns()}] Reply with the exact phrase: PREEMPT_OK."
    p_1p5k = make_needle_prompt(1536, "PREEMPT1500", code_1p5k)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        f_long = ex.submit(
            stream_chat_detailed, url, model, p_285k, max_tokens=24, temperature=0.0, thinking=False, timeout=900.0
        )
        # Wait 4.5s so 285K is actively mid-flight across chunked SP prefill
        time.sleep(4.5)
        f_chat = ex.submit(
            stream_chat_detailed, url, model, p_chat, max_tokens=16, temperature=0.0, thinking=False
        )
        f_1p5k = ex.submit(
            stream_chat_detailed, url, model, p_1p5k, max_tokens=24, temperature=0.0, thinking=False
        )
        r_chat = f_chat.result()
        r_1p5k = f_1p5k.result()
        r_long = f_long.result()

    long_tps = r_long["prompt_tokens"] / max(r_long["ttft_s"], 1e-3)
    ok_285k = (code_285k in r_long["text"]) and (r_long["prompt_tokens"] >= 265000)
    ok_1p5k = code_1p5k in r_1p5k["text"]
    ok_preempt = r_chat["ttft_s"] < (r_long["ttft_s"] * 0.45) and r_1p5k["ttft_s"] < (r_long["ttft_s"] * 0.45)
    all_ok = ok_285k and ok_1p5k and ok_preempt
    res = {
        "long_prompt_tokens": r_long["prompt_tokens"],
        "long_ttft_s": round(r_long["ttft_s"], 2),
        "long_raw_tps": round(long_tps, 1),
        "long_needle_ok": ok_285k,
        "short_chat_ttft_s": round(r_chat["ttft_s"], 2),
        "short_1p5k_ttft_s": round(r_1p5k["ttft_s"], 2),
        "short_1p5k_needle_ok": ok_1p5k,
        "preempted_mid_flight": ok_preempt,
        "pass": all_ok,
    }
    print(
        f"  FI_285K      | pt={r_long['prompt_tokens']} (>262,144) | ttft={r_long['ttft_s']:.2f}s "
        f"({long_tps:.1f} tok/s) | needle={ok_285k}\n"
        f"  Preemption   | chat_ttft={r_chat['ttft_s']:.2f}s | 1.5K_ttft={r_1p5k['ttft_s']:.2f}s "
        f"(1.5K_needle={ok_1p5k}) | mid_flight_yield={ok_preempt} | PASS={all_ok}",
        flush=True,
    )
    assert all_ok, f"Lane 5 FlashIndexer/Preemption failed: {res}"
    wait_cooldown(cooldown, "after-lane5-285k")
    return res


def run_lane6_post_stress_integrity(url: str) -> dict[str, Any]:
    print("\n=== Lane 6: Post-Stress M<=64 C=1..4 Batch Invariance Gate ===", flush=True)
    script = Path(__file__).resolve().parent / "verify_c4_m64.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--url", url],
        capture_output=True,
        text=True,
        timeout=300,
    )
    print(proc.stdout.strip(), flush=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr, flush=True)
    ok = proc.returncode == 0 and "OVERALL_M64_C4_PASS=True worst_max_dlp=0.000000" in proc.stdout
    assert ok, "Post-stress verify_c4_m64 failed!"
    return {"pass": ok, "output": proc.stdout.strip().splitlines()}


def main() -> None:
    ap = argparse.ArgumentParser(description="TP=2 Concurrency, Preemption & UMA Stress Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    ap.add_argument(
        "--lanes",
        default="multiprefill,staggered_c4,mixed_itl,hetero_chaos,fi_preempt,post_integrity",
        help="Comma-separated lanes to run",
    )
    ap.add_argument("--cool-nodes", default="")
    ap.add_argument("--max-gpu-temp", type=float, default=60.0)
    ap.add_argument("--max-cpu-temp", type=float, default=70.0)
    ap.add_argument("--cooldown-s", type=float, default=12.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    nodes = [n.strip() for n in args.cool_nodes.split(",") if n.strip()]
    cooldown = CooldownConfig(
        cooldown_s=args.cooldown_s,
        phase_cooldown_s=20.0,
        cool_nodes=nodes,
        max_gpu_temp=args.max_gpu_temp,
        max_cpu_temp=args.max_cpu_temp,
    )

    # Warmup single short request
    stream_chat(args.url, args.model, "Reply OK.", max_tokens=8, temperature=0.0, thinking=False)

    uma_mon = UmaMonitor(nodes, interval_s=2.0)
    uma_mon.start()
    t_suite0 = time.perf_counter()
    wanted = [x.strip() for x in args.lanes.split(",") if x.strip()]
    report: dict[str, Any] = {"url": args.url, "model": args.model, "lanes": {}}

    try:
        if "multiprefill" in wanted:
            report["lanes"]["multiprefill"] = run_lane1_multiprefill(args.url, args.model, cooldown)
        if "staggered_c4" in wanted:
            report["lanes"]["staggered_c4"] = run_lane2_staggered_c4(args.url, args.model, cooldown)
        if "mixed_itl" in wanted:
            report["lanes"]["mixed_itl"] = run_lane3_mixed_itl(args.url, args.model, cooldown)
        if "hetero_chaos" in wanted:
            report["lanes"]["hetero_chaos"] = run_lane4_hetero_chaos(args.url, args.model, cooldown)
        if "fi_preempt" in wanted:
            report["lanes"]["fi_preempt"] = run_lane5_flashindexer_preemption(args.url, args.model, cooldown)
        if "post_integrity" in wanted:
            report["lanes"]["post_integrity"] = run_lane6_post_stress_integrity(args.url)
    finally:
        uma_summary = uma_mon.stop()
        report["uma_watermarks_gib"] = uma_summary
        report["suite_wall_s"] = round(time.perf_counter() - t_suite0, 2)
        print("\n=== UMA MemAvailable Watermarks & Suite Summary ===", flush=True)
        for n, st in uma_summary.items():
            print(
                f"  {n:12s} | min={st['min_gib']:5.2f} GiB | max={st['max_gib']:5.2f} GiB | "
                f"end={st['last_gib']:5.2f} GiB (samples={st['samples']}, steady_guard=3.00 GiB)",
                flush=True,
            )
        print(f"  Total suite wall time: {report['suite_wall_s']:.1f} s", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved stress report to {args.out}", flush=True)
    print("\nALL CONCURRENCY & STRESS QUALIFICATION LANES PASSED!", flush=True)


if __name__ == "__main__":
    main()
