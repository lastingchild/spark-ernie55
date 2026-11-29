"""ERNIE 5.5 dense FP8 projections: DeepGEMM (reference) against the TileLang block-32 path.

    linear_check.py <checkpoint dir> [--rows 1,16,64,4096] [--only NAME,...]

Each projection is built twice as a vLLM ReplicatedLinear from the checkpoint's FP8 weights and
128x128 scales (fused shards stacked as vLLM stacks them): once with Fp8Config (DeepGEMM on GB10),
once with Ernie5_5TileLangFP8LinearMethod (scales relaid to 32x32 e8m0, MXFP8 activations,
DeepSeek V4.1's mxfp8_gemm). Both are compared with a float32 product of the dequantized weight,
and timed per row count with a cold L2 (a 128 MiB write between launches), CUDA events around the
call only. "/2" rows are the TP2 shard of a column- or row-parallel projection.
"""

import argparse
import os
import sys

import torch

# name: (layer, tensors stacked along N, TP split: "col" | "row" | None)
PROJECTIONS = {
    "hca_qa_kv": (1, ["self_attn.linear_q_down_proj", "self_attn.linear_kv_proj"], None),
    "hca_q_up": (1, ["self_attn.linear_q_up_proj"], "col"),
    "hca_gate": (1, ["self_attn.gate_proj"], "col"),
    "hca_o": (1, ["self_attn.o_proj"], "row"),
    "dsa_qa_kva": (2, ["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"], None),
    "dsa_q_b": (2, ["self_attn.q_b_proj"], "col"),
    "dsa_gate": (2, ["self_attn.gate_proj"], "col"),
    "dsa_o": (2, ["self_attn.o_proj"], "row"),
    "idx_q_b": (2, ["self_attn.core_attention.indexer.wq_b"], None),
    "lat_fc1": (1, ["block_sparse_moe.fc1_latent_proj"], None),
    "lat_fc2": (1, ["block_sparse_moe.fc2_latent_proj"], None),
    "shared_w13": (1, ["block_sparse_moe.shared_experts.w1", "block_sparse_moe.shared_experts.w3"], "col"),
    "shared_w2": (1, ["block_sparse_moe.shared_experts.w2"], "row"),
    "dense_gate_up": (0, ["mlp.gate_proj", "mlp.up_proj"], "col"),
    "dense_down": (0, ["mlp.down_proj"], "row"),
}


def load(ckpt, layer, parts):
    from safetensors import safe_open

    path = os.path.join(ckpt, "model-00001-of-00001.safetensors")
    ws, ss = [], []
    with safe_open(path, framework="pt", device="cuda") as f:
        for part in parts:
            base = f"model.layers.{layer}.{part}"
            ws.append(f.get_tensor(f"{base}.weight"))
            ss.append(f.get_tensor(f"{base}.weight_scale_inv"))
    for w in ws[:-1]:
        assert w.shape[0] % 128 == 0, "stacked shards must start on 128-row blocks"
    return torch.cat(ws), torch.cat(ss)


def shard(w, s, split):
    if split == "col":
        n = w.shape[0] // 2
        return w[:n].contiguous(), s[: n // 128].contiguous()
    k = w.shape[1] // 2
    return w[:, :k].contiguous(), s[:, : k // 128].contiguous()


def dequant(w, s):
    n, k = w.shape
    scale = s.float().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return w.float() * scale


def build(method, w, s):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    n, k = w.shape
    with torch.device("cuda"):
        layer = ReplicatedLinear(
            k, n, bias=False, params_dtype=torch.bfloat16, quant_config=method, prefix="probe", return_bias=False
        )
    layer.weight.data.copy_(w)
    layer.weight_scale_inv.data.copy_(s)
    layer.quant_method.process_weights_after_loading(layer)
    declare = getattr(layer.quant_method, "declare_layer_kernels", None)
    if declare is not None:
        declare(layer)  # outside a runner: compiles and binds now
    return layer


def timed(fn, x, flush, reps=20):
    times = []
    for _ in range(reps):
        flush.add_(1)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(x)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2] * 1000  # median, microseconds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt")
    ap.add_argument("--rows", default="1,16,64,4096")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    rows_list = [int(r) for r in args.rows.split(",")]

    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.models.ernie5_5.nvidia.quant_config import Ernie5_5TileLangFP8Config

    # Fp8LinearMethod reads the model dtype from the current config.
    config = EngineArgs(model=args.ckpt, trust_remote_code=True, enforce_eager=True, dtype="bfloat16").create_engine_config()
    with set_current_vllm_config(config):
        init_distributed_environment(1, 0, "tcp://127.0.0.1:29591", 0)
        initialize_model_parallel(1)
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(torch.device("cuda"))
    torch.manual_seed(0)
    # vLLM builds layers under the model dtype; Fp8LinearMethod's output dtype reads it.
    torch.set_default_dtype(torch.bfloat16)
    flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
    base = Fp8Config(is_checkpoint_fp8_serialized=True, activation_scheme="dynamic", weight_block_size=[128, 128])
    tile = Ernie5_5TileLangFP8Config(base)
    names = [n for n in PROJECTIONS if not args.only or n in args.only.split(",")]
    print(f"{'projection':16} {'N x K':>13} {'rel ref':>9} {'rel tl':>9}  " + "  ".join(f"{'M=' + str(r):>17}" for r in rows_list))
    print(f"{'':16} {'':>13} {'':>9} {'':>9}  " + "  ".join(f"{'us ref / tl':>17}" for _ in rows_list))
    total = {r: [0.0, 0.0] for r in rows_list}
    name_kernel_printed = False
    with set_current_vllm_config(config), torch.inference_mode():
        for name in names:
            layer_id, parts, split = PROJECTIONS[name]
            w_full, s_full = load(args.ckpt, layer_id, parts)
            variants = [("", w_full, s_full)] + ([("/2", *shard(w_full, s_full, split))] if split else [])
            for tag, w, s in variants:
                ref_layer = build(base, w, s)
                tl_layer = build(tile, w, s)
                if not name_kernel_printed:
                    kernel = getattr(ref_layer.quant_method, "fp8_linear", None)
                    print(f"reference kernel: {type(kernel).__name__}", flush=True)
                    name_kernel_printed = True
                wf = dequant(w, s)
                x = torch.randn(64, w.shape[1], device="cuda", dtype=torch.bfloat16)
                want = x.float() @ wf.T
                rel = lambda y: ((y.float() - want).norm() / want.norm()).item()  # noqa: E731
                cells = []
                for r in rows_list:
                    xr = torch.randn(r, w.shape[1], device="cuda", dtype=torch.bfloat16)
                    a = timed(ref_layer, xr, flush)
                    b = timed(tl_layer, xr, flush)
                    total[r][0] += a
                    total[r][1] += b
                    cells.append(f"{a:8.1f} /{b:7.1f}")
                print(f"{name + tag:16} {w.shape[0]:>6} x {w.shape[1]:<6} {rel(ref_layer(x)):9.2e} {rel(tl_layer(x)):9.2e}  " + "  ".join(cells), flush=True)
                del ref_layer, tl_layer
    print("sum" + " " * 46 + "  ".join(f"{t[0]:8.1f} /{t[1]:7.1f}" for t in total.values()))


if __name__ == "__main__":
    sys.exit(main())
