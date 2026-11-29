"""Check ERNIE's DSA reference path (FlashInfer 0.6.18 SM120 sparse MLA) against a float32 torch reference.

    fi_dsa_check.py         (inside the dev image, one GPU)

ERNIE DSA = 64 heads, qk 576 (512 latent + 64 rope), v 512, fp8_ds_mla KV (656 B rows, page 64), per
head sink, 2,048 indexer + 128 window slots (2,176 wide, -1 = skipped). The cache is laid out like
the block-major one: page views with a block stride of lcm(512, 584, 656). For 8 queries (decode
kernels) and 200 (prefill orchestrator) it runs the two pieces with sm120_pack_pages /
sm120_merge_pieces from the model and compares with the reference. The kernel quantizes Q to fp8,
so about 3e-2 relative error is the kernel's own; a broken path shows up near 1.
"""

import torch

from vllm.models.ernie5_5.nvidia.attention import (
    _SM120_DECODE_MAX_TOKENS,
    sm120_merge_pieces,
    sm120_pack_pages,
)
from vllm.utils.flashinfer import flashinfer_trtllm_batch_decode_with_kv_cache_mla

torch.manual_seed(0)
dev = "cuda"
H, L, R, PAGE, NBLK = 64, 512, 64, 64, 96
STRIDE = 1_532_416  # lcm(512, 584, 656)
scale = 256**-0.5


def make_cache():
    """fp8_ds_mla rows (512 fp8 latent | 4 fp32 pow2 scales | 64 bf16 rope) in strided pages."""
    n = NBLK * PAGE
    lat = torch.randn(n, L, device=dev) * 0.5
    scales = torch.pow(2.0, torch.randint(-2, 2, (n, 4), device=dev).float())
    q8 = (lat.view(n, 4, 128) / scales[..., None]).to(torch.float8_e4m3fn)
    rope = (torch.randn(n, R, device=dev) * 0.5).to(torch.bfloat16)
    rows = torch.cat(
        [q8.view(n, L).view(torch.uint8), scales.view(torch.uint8).view(n, 16), rope.view(torch.uint8).view(n, 128)],
        dim=1,
    )
    big = torch.zeros(NBLK, STRIDE, dtype=torch.uint8, device=dev)
    big[:, : PAGE * 656] = rows.view(NBLK, -1)
    kv_ref = torch.cat([(q8.float() * scales[..., None]).view(n, L), rope.float()], dim=1)
    return big[:, : PAGE * 656].view(NBLK, PAGE, 656), kv_ref


def reference(q, kv, idx, sink):
    outs = []
    for t in range(q.shape[0]):
        k = kv[idx[t][idx[t] >= 0]]
        s = (q[t] @ k.T) * scale
        o = torch.softmax(s, dim=-1) @ k[:, :L]
        outs.append(o * torch.sigmoid(torch.logsumexp(s, dim=-1) - sink)[:, None])
    return torch.stack(outs)


def piece(q, kv, cols):
    out = torch.empty(q.shape[0], H, L, dtype=torch.bfloat16, device=dev)
    ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=dev)
    o, lse = flashinfer_trtllm_batch_decode_with_kv_cache_mla(
        query=q.unsqueeze(1), kv_cache=kv.unsqueeze(1), workspace_buffer=ws,
        qk_nope_head_dim=192, kv_lora_rank=L, qk_rope_head_dim=R,
        block_tables=cols.unsqueeze(1), seq_lens=None, max_seq_len=cols.shape[1],
        out=out.unsqueeze(1), bmm1_scale=scale, bmm2_scale=1.0,
        sparse_mla_top_k=cols.shape[1], sinks=None, kv_scale_format="pow2_fp32", return_lse=True,
    )
    return o.squeeze(1), lse


def model_path(q, cache, idx, sink):
    kv, indices = cache, idx
    if q.shape[0] > _SM120_DECODE_MAX_TOKENS:
        kv, indices = sm120_pack_pages(cache, idx)
    tail = torch.full((idx.shape[0], 2048), -1, dtype=torch.int32, device=dev)
    tail[:, :128] = indices[:, 2048:]
    oa, la = piece(q, kv, indices[:, :2048].contiguous())
    ob, lb = piece(q, kv, tail)
    return sm120_merge_pieces(oa, la, ob, lb, sink)


cache, kv = make_cache()
sink = torch.randn(H, device=dev) * 2
N = NBLK * PAGE
worst = 0.0
for T in (8, 200):
    q = (torch.randn(T, H, L + R, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.full((T, 2176), -1, dtype=torch.int32, device=dev)
    for t in range(T):
        n = [2176, 2100, 1500, 300, 1][t % 5]  # filled slots, the rest -1
        idx[t, :n] = torch.randperm(N, device=dev)[:n].int()
    got = model_path(q, cache, idx, sink)
    want = reference(q.float(), kv, idx.long(), sink)
    rel = ((got - want).norm() / want.norm()).item()
    worst = max(worst, rel)
    kind = "decode kernels" if T <= _SM120_DECODE_MAX_TOKENS else "prefill orchestrator"
    print(f"T={T:4} ({kind}): rel {rel:.2e}  nonfinite {int((~torch.isfinite(got)).sum())}")
print("PASS" if worst < 0.05 else "FAIL", f"worst rel {worst:.2e}")
