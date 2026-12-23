"""Profile one prefill or one decode run on a vLLM server started with --profiler-config torch.

    profile_run.py prefill|decode [--url http://127.0.0.1:8100] [--words 2700]

prefill: a fresh filler prompt (no prefix-cache hit) of about --words words, max_tokens 1.
decode: a short prompt, 128 tokens. Brackets the request with /start_profile and /stop_profile;
traces land in each rank's torch_profiler_dir. Read them with trace_top.py.
"""

import argparse
import json
import random
import time
import urllib.request

WORDS = "ledger invoice audit river maple quarter tax harbor signal copper lantern meadow falcon orbit".split()


def post(url, body=None):
    req = urllib.request.Request(url, json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=["prefill", "decode"])
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    ap.add_argument("--words", type=int, default=2700)
    a = ap.parse_args()
    rng = random.Random()
    if a.mode == "prefill":
        salt = rng.randrange(10**9)
        text = f"Document {salt}. " + " ".join(rng.choice(WORDS) for _ in range(a.words)) + "\n\nQuestion: how many words?"
        max_tokens = 1
    else:
        text, max_tokens = "Write a short story about a lighthouse keeper.", 128
    body = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}}
    post(a.url + "/v1/chat/completions", dict(body, messages=[{"role": "user", "content": "warm up"}], max_tokens=4))
    post(a.url + "/start_profile")
    t = time.time()
    r = json.loads(post(a.url + "/v1/chat/completions", body))
    dt = time.time() - t
    post(a.url + "/stop_profile")
    print(json.dumps({"mode": a.mode, "seconds": round(dt, 2), "usage": r["usage"]}))


if __name__ == "__main__":
    main()
