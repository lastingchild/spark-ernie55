"""GPU time per kernel for ERNIE 5.5 decode and prefill, grouped by layer kind: what to port first.

    opprof.py <model dir> [--batch 1] [--context 3000] [--decode 32] [--tp 1] [--moe-backend b12x]

Runs the model offline in eager mode, prefills `batch` deterministic prompts of `context` tokens,
then profiles `decode` decode steps (torch.profiler, CUDA activity only). Prints the top kernels by
total GPU time and the per-step sum. Eager mode adds launch gaps that CUDA graphs remove in serving,
so read the kernel sums, not wall time. Also profiles one prefill chunk.
On a layer cut (trim.py) the per-layer numbers scale with the layer counts of the full model.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from collections import defaultdict

WORDS = "the of and to in is was for on that with 회계 세무 신고 법인 소득 0 1 2 3 , .".split()


def ids_for(tokenizer, length, seed):
    rng = random.Random(seed)
    ids = []
    while len(ids) < length:
        ids += tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(12)) + ".\n", add_special_tokens=False)
    return ids[:length]


def table(prof, steps, label, top):
    totals = defaultdict(lambda: [0.0, 0])
    for evt in prof.events():
        if evt.device_type.name == "CUDA" and evt.device_time > 0:
            t = totals[evt.name]
            t[0] += evt.device_time
            t[1] += 1
    total = sum(v[0] for v in totals.values())
    print(f"\n== {label}: GPU kernel time {total / steps / 1000:.3f} ms per step ({steps} steps)")
    print(f"   {'share':>6} {'ms/step':>8} {'calls/step':>10}  kernel")
    for name, (us, n) in sorted(totals.items(), key=lambda kv: -kv[1][0])[:top]:
        print(f"   {us / total:6.1%} {us / steps / 1000:8.3f} {n / steps:10.1f}  {name[:110]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--context", type=int, default=3000)
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--moe-backend", default="tilelang")
    ap.add_argument("--top", type=int, default=30)
    args = ap.parse_args()

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from torch.profiler import ProfilerActivity, profile

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        moe_backend=args.moe_backend,
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=max(args.batch, 1),
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.5,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    tok = llm.get_tokenizer()
    prompts = [TokensPrompt(prompt_token_ids=ids_for(tok, args.context, s)) for s in range(args.batch)]
    llm.generate(prompts, SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True), use_tqdm=False)

    engine = llm.llm_engine
    params = SamplingParams(max_tokens=args.decode + 1, temperature=0.0, ignore_eos=True)
    for i, p in enumerate(prompts):
        engine.add_request(f"d{i}", p, params)
    # Step through the prefill (chunks of 4096 tokens per step across the batch) unprofiled.
    prefill_steps = -(-args.context * args.batch // 4096)
    for _ in range(prefill_steps):
        engine.step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(args.decode):
            engine.step()
        torch.cuda.synchronize()
    while engine.has_unfinished_requests():
        engine.step()
    table(prof, args.decode, f"decode batch {args.batch} @ {args.context} ctx", args.top)

    engine.add_request("pf", TokensPrompt(prompt_token_ids=ids_for(tok, 4096, 99)), SamplingParams(max_tokens=1))
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        engine.step()
        torch.cuda.synchronize()
    while engine.has_unfinished_requests():
        engine.step()
    table(prof, 1, "prefill chunk 4096 tokens", args.top)


if __name__ == "__main__":
    sys.exit(main())
