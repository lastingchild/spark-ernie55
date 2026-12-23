"""Quick quality sheet for an ERNIE 5.5 endpoint: Korean accounting / tax / arithmetic with checkable answers.

    sanity.py [--url http://127.0.0.1:8100] [--model ernie] [--effort high]

Each item has the strings a correct answer must contain (any one of each group). Prints the answer's
head, the check, tokens and time. Not a benchmark: it tells a working model from a broken path
(wrong kernel, bad merge) in a few minutes, and compares a candidate image with the reference.
"""

import argparse
import json
import time
import urllib.request

ITEMS = [
    ("bond", "액면 10,000원, 표면이자율 연 5%(연 1회 지급), 만기 3년, 시장이자율 연 7%인 채권의 현재가격을 원 단위까지 계산해 줘. 마지막 줄에 '답: <숫자>원'.",
     [["9,475", "9475", "9,474", "9474"]]),
    ("vat_entry", "상품 1,100,000원(부가가치세 포함)을 외상으로 매입했다. 일반과세자 기준 분개를 차변 · 대변으로 써 줘.",
     [["1,000,000", "1000000"], ["100,000", "100000"], ["부가세대급금", "부가가치세대급금"], ["외상매입금"]]),
    ("vat_rate", "한국 부가가치세의 기본 세율은 몇 퍼센트야? 숫자만 먼저 말하고 한 문장으로 설명해.",
     [["10%", "10 %", "10퍼센트", "100분의 10"]]),
    ("depreciation", "취득원가 5,000,000원, 잔존가치 500,000원, 내용연수 5년인 기계를 정액법으로 상각할 때 연 감가상각비는?",
     [["900,000", "900000", "90만"]]),
    ("korean", "'기장'이라는 회계 용어를 세무사 사무실 신입에게 두 문장으로 설명해 줘.",
     [["장부", "기록"]]),
    ("arith", "17 × 23 + 144 ÷ 12 를 계산해. 답만.",
     [["403"]]),
]


def ask(a, prompt):
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": a.max_tokens,
            "chat_template_kwargs": {"reasoning_effort": a.effort}}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    m = r["choices"][0]["message"]
    return m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or "", r["usage"], time.time() - t, r["choices"][0]["finish_reason"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--max-tokens", type=int, default=8192)
    a = ap.parse_args()
    passed = 0
    for name, prompt, groups in ITEMS:
        content, reasoning, usage, dt, finish = ask(a, prompt)
        ok = all(any(s in content for s in g) for g in groups)
        passed += ok
        rate = usage["completion_tokens"] / dt
        print(f"== {name}: {'PASS' if ok else 'FAIL'}  {usage['completion_tokens']} tok ({len(reasoning)} chars thinking) "
              f"{dt:.1f}s ~{rate:.1f} tok/s finish={finish}")
        print("   " + content.strip().replace("\n", "\n   ")[:600])
    print(f"\n{passed}/{len(ITEMS)} passed")


if __name__ == "__main__":
    main()
