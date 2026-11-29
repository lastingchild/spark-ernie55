#!/usr/bin/env python3
"""Standard benchmark suite for ERNIE 5.5 Flash Preview on Spark TP2.

Measures decode-code, decode-prose (KO T=0 & T=0.6), decode-en, prefill-4k,
prefill-8k, DSpark mean acceptance length, ms/step, and quality sample.
"""

import argparse
import json
import re
import time
import urllib.request


def get_metrics(base: str) -> dict[str, float]:
    txt = urllib.request.urlopen(f"{base}/metrics", timeout=10).read().decode()
    out = {}
    for k in (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    ):
        m = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9.eE+-]+)", txt, re.M)
        out[k] = float(m.group(1)) if m else 0.0
    return out


def run_req(
    base: str,
    messages: list[dict],
    max_tokens: int = 256,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
) -> dict:
    body = json.dumps(
        {
            "model": "ernie",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
        }
    ).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    m0 = get_metrics(base)
    t0 = time.perf_counter()
    ttft = None
    usage = None
    chunks = []
    with urllib.request.urlopen(req, timeout=240) as resp:
        for line in resp:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            d = json.loads(payload)
            if d.get("usage"):
                usage = d["usage"]
            choices = d.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (
                    delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("reasoning_content")
                    or ""
                )
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(txt)
    t1 = time.perf_counter() - t0
    m1 = get_metrics(base)
    drafts = m1["vllm:spec_decode_num_drafts_total"] - m0["vllm:spec_decode_num_drafts_total"]
    acc = (
        m1["vllm:spec_decode_num_accepted_tokens_total"]
        - m0["vllm:spec_decode_num_accepted_tokens_total"]
    )
    pt = usage["prompt_tokens"] if usage else 0
    ct = usage["completion_tokens"] if usage else 0
    dec_t = max(t1 - (ttft or 0.0), 1e-6)
    return {
        "pt": pt,
        "ct": ct,
        "ttft": ttft or t1,
        "total": t1,
        "prefill_tps": pt / max(ttft or t1, 1e-6),
        "decode_tps": max(ct - 1, 1) / dec_t,
        "wall_tps": ct / t1,
        "drafts": drafts,
        "mean_acc": (1.0 + acc / drafts) if drafts > 0 else 0.0,
        "ms_per_step": (dec_t * 1000.0 / drafts) if drafts > 0 else 0.0,
        "text": "".join(chunks),
    }


def show(name: str, r: dict) -> None:
    print(
        f"[{name:16s}] pt={r['pt']:4d} ct={r['ct']:3d} "
        f"ttft={r['ttft']:.3f}s tot={r['total']:.3f}s "
        f"pf={r['prefill_tps']:6.1f} dec={r['decode_tps']:5.1f} wall={r['wall_tps']:5.1f} tok/s | "
        f"steps={r['drafts']:3.0f} acc={r['mean_acc']:.2f} step={r['ms_per_step']:.1f}ms",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    # Warmup
    _ = run_req(base, [{"role": "user", "content": "Say ok"}], max_tokens=16, temperature=0.0)

    r_code = run_req(
        base,
        [
            {
                "role": "user",
                "content": (
                    "Write a complete, production-ready Python implementation of an async LRU cache "
                    "with TTL expiration, per-key lock coalescing, and unit tests. Output code only."
                ),
            }
        ],
        max_tokens=256,
        temperature=0.0,
    )
    show("decode-code T=0", r_code)

    ko_prompt = (
        "한국의 부가가치세법상 간이과세자와 일반과세자의 차이점, 세금계산서 발급 의무, "
        "매입세액공제 방식, 전환 기준을 실무 사례 중심으로 자세히 설명해 주세요."
    )
    r_prose0 = run_req(base, [{"role": "user", "content": ko_prompt}], max_tokens=256, temperature=0.0)
    show("decode-ko T=0", r_prose0)

    r_prose6 = run_req(base, [{"role": "user", "content": ko_prompt}], max_tokens=256, temperature=0.6)
    show("decode-ko T=0.6", r_prose6)

    r_en = run_req(
        base,
        [
            {
                "role": "user",
                "content": "Write a short story about a lighthouse keeper who discovers an old brass astrolabe.",
            }
        ],
        max_tokens=256,
        temperature=0.0,
    )
    show("decode-en T=0", r_en)

    nonce = str(int(time.time()))
    block = (
        "The quick brown fox jumps over the lazy dog while analyzing distributed matrix "
        "multiplication, cache line alignment, memory bandwidth saturation, and tensor parallel "
        "synchronization across dual Grace Blackwell nodes. "
    )
    p4k = (
        f"Run {nonce}: "
        + " ".join(f"[{i}] {block}" for i in range(110))
        + "\nSummarize the main technical theme in one short sentence."
    )
    r_pf4 = run_req(base, [{"role": "user", "content": p4k}], max_tokens=8, temperature=0.0)
    show("prefill-4k", r_pf4)

    p8k = (
        f"Run {nonce}B: "
        + " ".join(f"[{i}] {block}" for i in range(220))
        + "\nSummarize the main technical theme in one short sentence."
    )
    r_pf8 = run_req(base, [{"role": "user", "content": p8k}], max_tokens=8, temperature=0.0)
    show("prefill-8k", r_pf8)

    print("\n--- Quality sample (KO T=0, first 350 chars) ---")
    print(r_prose0["text"][:350])


if __name__ == "__main__":
    main()
