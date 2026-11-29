"""Per-layer reference dumps of ERNIE 5.5 and their comparison: the yardstick for each TileLang op.

    refdump.py dump <model dir> <out dir> [--points REGEX] [--inputs] [--tp N] [--lengths 300,3000,12000]
    refdump.py compare <reference dir> <candidate dir>

dump runs the model offline in eager mode inside the dev image, with forward hooks on the modules whose
name matches --points (default: every decoder layer's attn, ffn and layer output, the final norm) plus
the logits. Prompts are deterministic synthetic token sequences of the given lengths, run one at a
time (prefix caching off, one sequence) so two dumps see the same steps: chunked prefill, then
DECODE_STEPS greedy decode steps. Each worker writes <out>/<prompt>.rank<r>.pt.

Rows: a step with more than MAX_ROWS tokens keeps MAX_ROWS rows spread over it (indices saved), so
long prompts stay small. --inputs also keeps the tensor inputs of each hooked module, for replaying an
op in isolation.

compare reports, per point and phase (prefill / decode), the worst relative L2 error
||cand - ref|| / ||ref|| over steps and the worst max-abs difference, and for the logits the greedy
token agreement. Dump the reference twice first: the second against the first is the noise floor
that a kernel change is judged against.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import sys

MAX_ROWS = 256
DECODE_STEPS = 8
DEFAULT_POINTS = r"^model\.(layers\.\d+(\.attn|\.ffn)?|norm)$"
WORDS = (
    "the of and to in is was for on that with as by at from his it an were are which be this has "
    "also or had its not but first one their new after they who her been two she all when there "
    "회계 세무 신고 법인 소득 부가가치세 원천징수 감가상각 이월 결손금 공제 감면 수입 비용 자산 부채 "
    "0 1 2 3 4 5 6 7 8 9 , . ; : ( ) = + - %"
).split()


# --- worker side (runs inside each vLLM worker through apply_model) ---------------------------


def _rows(t, max_rows):
    import torch

    n = t.shape[0]
    if n <= max_rows:
        return None, t
    idx = torch.linspace(0, n - 1, max_rows, device=t.device).round().long().unique()
    return idx.cpu(), t.index_select(0, idx)


def _keep(t, max_rows):
    idx, kept = _rows(t.detach(), max_rows)
    return {"shape": list(t.shape), "rows": idx, "data": kept.cpu().clone()}


def install_hooks(model, points: str, inputs: bool, max_rows: int):
    import torch

    state = {"steps": [], "inputs": [], "records": {}}
    model._refdump = state
    pattern = re.compile(points)

    def tensors(obj):
        if isinstance(obj, torch.Tensor):
            return [obj]
        if isinstance(obj, (tuple, list)):
            return [o for o in obj if isinstance(o, torch.Tensor)]
        return []

    def record(name, value):
        step = len(state["steps"]) - 1
        state["records"].setdefault(name, []).append((step, _keep(value, max_rows)))

    def make(name):
        def pre(_module, args):
            if inputs:
                for k, t in enumerate(tensors(args)):
                    if t.dim() >= 1 and t.is_floating_point():
                        record(f"{name}:in{k}", t)

        def post(_module, _args, out):
            outs = tensors(out)
            if len(outs) == 1:
                record(name, outs[0])
            else:
                for k, t in enumerate(outs):
                    record(f"{name}.{k}", t)

        return pre, post

    def step_pre(_module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        state["steps"].append(int(input_ids.shape[0]))
        # Token ids and positions of the step: compare only steps whose inputs match.
        state["inputs"].append((input_ids.cpu().tolist(), positions.cpu().tolist()))

    handles = [model.register_forward_pre_hook(step_pre, with_kwargs=True)]
    names = []
    for name, module in model.named_modules():
        if name and pattern.search(name):
            pre, post = make(name)
            handles += [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]
            names.append(name)

    orig = model.compute_logits

    def compute_logits(hidden_states):
        logits = orig(hidden_states)
        if logits is not None:
            record("logits", logits.float())
        return logits

    model.compute_logits = compute_logits
    state["handles"] = handles
    return names


def flush(model, path: str):
    import torch
    import torch.distributed as dist

    state = model._refdump
    rank = dist.get_rank() if dist.is_initialized() else 0
    out = f"{path}.rank{rank}.pt"
    torch.save({k: state[k] for k in ("steps", "inputs", "records")}, out)
    state["steps"], state["inputs"], state["records"] = [], [], {}
    return out


# --- driver ----------------------------------------------------------------------------------


def prompt_ids(tokenizer, length: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    ids: list[int] = []
    while len(ids) < length:
        sentence = " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 18)))
        ids += tokenizer.encode(sentence + ".\n", add_special_tokens=False)
    return ids[:length]


def dump(args) -> None:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        moe_backend=args.moe_backend,
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=1,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=True,
        enable_prefix_caching=False,
        kernel_config=json.loads(args.kernel_config),
    )
    names = llm.apply_model(
        lambda m: install_hooks(m, args.points, args.inputs, MAX_ROWS)
    )[0]
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(max_tokens=DECODE_STEPS, temperature=0.0, ignore_eos=True)
    meta = {"points": names, "args": vars(args), "prompts": {}, "image": os.environ.get("ERNIE_IMAGE")}
    for k, length in enumerate(int(x) for x in args.lengths.split(",")):
        ids = prompt_ids(tokenizer, length, seed=k)
        result = llm.generate([TokensPrompt(prompt_token_ids=ids)], params, use_tqdm=False)[0]
        label = f"p{length}"
        files = llm.apply_model(lambda m, p=str(out / label): flush(m, p))
        meta["prompts"][label] = {"length": length, "output": list(result.outputs[0].token_ids), "files": files}
        print(f"{label}: generated {list(result.outputs[0].token_ids)}", flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"dump -> {out} ({len(names)} hooked modules + logits)")


def _health(t):
    """Non-finite count and count of |x| > 1e4 (bf16 activations of this model stay far below)."""
    import torch

    bad = int((~torch.isfinite(t)).sum())
    big = int((t.abs() > 1e4).sum())
    return bad, big


def compare(args) -> None:
    import torch

    ref, cand = pathlib.Path(args.ref), pathlib.Path(args.cand)
    mref = json.loads((ref / "meta.json").read_text())
    mcand = json.loads((cand / "meta.json").read_text())
    worst = 0.0
    for label in mref["prompts"]:
        if label not in mcand["prompts"]:
            print(f"{label}: missing in candidate")
            continue
        a = torch.load(ref / f"{label}.rank0.pt", weights_only=False)
        b = torch.load(cand / f"{label}.rank0.pt", weights_only=False)
        n = 0
        while n < min(len(a["inputs"]), len(b["inputs"])) and a["inputs"][n] == b["inputs"][n]:
            n += 1
        print(f"\n== {label}  steps {a['steps']}  same inputs for steps 0..{n - 1}")
        print(f"   {'point':28} {'phase':7} {'rel_l2':>10} {'max_abs':>10}  worst step  ref bad/big  cand bad/big")
        for name, recs in a["records"].items():
            other = dict(b["records"].get(name, []))
            for phase in ("prefill", "decode"):
                rows = [(st, r) for st, r in recs if st < n and (a["steps"][st] > 1) == (phase == "prefill")]
                if not rows:
                    continue
                rel, mx, at, agree, total = 0.0, 0.0, None, 0, 0
                hr, hc = [0, 0], [0, 0]
                for st, r in rows:
                    c = other.get(st)
                    if c is None or c["shape"] != r["shape"]:
                        print(f"   {name:28} {phase:7} step {st}: {'missing' if c is None else c['shape']}")
                        continue
                    x, y = r["data"].float(), c["data"].float()
                    for h, t in ((hr, x), (hc, y)):
                        bad, big = _health(t)
                        h[0] += bad
                        h[1] += big
                    ok = torch.isfinite(x) & torch.isfinite(y)
                    x, y = torch.where(ok, x, 0.0), torch.where(ok, y, 0.0)
                    d = (y - x).norm().item() / max(x.norm().item(), 1e-30)
                    if d >= rel:
                        rel, at = d, st
                    mx = max(mx, (y - x).abs().max().item())
                    if name == "logits":
                        agree += int((x.argmax(-1) == y.argmax(-1)).sum())
                        total += x.shape[0]
                extra = f"  argmax {agree}/{total}" if total else ""
                val = f"{rel:10.3e} {mx:10.3e}" if rel or mx else f"{'exact':>10} {'':>10}"
                print(f"   {name:28} {phase:7} {val}  {str(at):>10}  {hr[0]:>4}/{hr[1]:<6} {hc[0]:>5}/{hc[1]:<6}{extra}")
                worst = max(worst, rel)
    print(f"\nworst rel_l2 = {worst:.3e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("model")
    d.add_argument("out")
    d.add_argument("--points", default=DEFAULT_POINTS)
    d.add_argument("--inputs", action="store_true")
    d.add_argument("--tp", type=int, default=1)
    d.add_argument("--lengths", default="300,3000,12000")
    d.add_argument("--moe-backend", default="tilelang")
    d.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    d.add_argument("--kernel-config", default="{}", help="KernelConfig fields as JSON")
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("cand")
    args = ap.parse_args()
    {"dump": dump, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
