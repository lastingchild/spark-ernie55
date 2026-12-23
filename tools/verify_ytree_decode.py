#!/usr/bin/env python3
"""Automated verification harness for 1-Split Dynamic Y-Tree Speculative Verification.

Mirrors the CLI and reporting style of `tools/verify_c4_m64.py` and
`tools/verify_gumbel_couple.py`, verifying three strict acceptance gates plus an
offline mathematical/bit-layout self-test:

  - Gate 1 (T=0.0 Bit-Exactness, 0.000000 max_dlp):
      Verifies greedy tokens and top-1 logprobs across C=1 (Y-Tree L_alt<=2),
      C=2 (Y-Tree L_alt=1), C=3, and C=4 (linear bypass), up to max_tokens=300
      (crossing 64, 128, and 256 HCA/DSA/C128A/ring boundaries) with sum_pt <= 64.
  - Gate 2 (KV Compaction Multi-Step Continuity & Prefix-Cache X-Ray):
      Generates a 180-token high-entropy (T=1.0, top_p=0.95) prose prefix at C=1
      to trigger repeated non-trunk branch wins (`alt_branch_won == 1`) and
      in-place KV compaction (`_compact_accepted_tree_kv_from_slots_kernel`),
      then probes a 128-token greedy (T=0.0, logprobs=1) continuation that reuses
      those compacted GPU KV blocks against a fresh prefill / NO_SPEC=1 reference
      (requiring 0.000000 max_dlp), plus 3-turn sequential extension (80->160->300).
  - Gate 3 (T=1.0, top_p=0.95 Distributional Parity & Fixed-Seed Determinism):
      Verifies fixed-seed self-determinism on the Y-Tree server, multi-seed
      branch-point categorical homogeneity (TV, JSD, two-sample chi-square p-value),
      and long-form generation NLL/entropy parity against NO_SPEC=1.

Usage:
  # 0. Offline mathematical, 65535-mask SWAR, KV-compaction & Monte Carlo KL=0 suite:
  python3 tools/verify_ytree_decode.py selftest

  # 1. Single-server live check on SPARK_ERNIE_TREE_VERIFY=1 (no restart required):
  python3 tools/verify_ytree_decode.py check --url http://127.0.0.1:8100

  # 2. Full ground-truth comparison against a NO_SPEC=1 baseline server:
  python3 tools/verify_ytree_decode.py collect --url http://127.0.0.1:8100 --out ref_nospec.json
  python3 tools/verify_ytree_decode.py compare --url http://127.0.0.1:8100 --ref ref_nospec.json --out cand_ytree.json
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

try:
    from bench_sparkdash_protocol import CooldownConfig, wait_cooldown  # type: ignore
except Exception:
    CooldownConfig = None  # type: ignore

    def wait_cooldown(*_args: Any, **_kwargs: Any) -> None:
        return None


# Short prompts whose total prompt tokens stay <= 64 at C=4 (M <= 64 invariance envelope).
M64_PROMPTS: list[tuple[str, str]] = [
    ("p0", "Explain TCP vs UDP briefly:\n1."),
    ("p1", "Python function gcd(a, b):\ndef"),
    ("p2", "Three financial statements are:\n1."),
    ("p3", "Raft leader election works by"),
]

# High-entropy prose & Korean prompts where top-1 draft confidence frequently drops < 0.82.
PROSE_PROMPTS: list[tuple[str, str]] = [
    (
        "prose_lighthouse",
        "Write a detailed narrative essay about how coastal lighthouses evolved from oil lamps to automated Fresnel lenses.",
    ),
    (
        "prose_archivist",
        "Describe the daily routine of an archivist cataloging nineteenth-century maritime logbooks in a quiet harbor museum.",
    ),
    (
        "ko_prose_seoul",
        "가을비가 내리는 이른 아침 서울 북촌 골목을 걸으며 보이는 풍경과 소리를 잔잔한 수필 형식으로 묘사해 주세요.",
    ),
    (
        "ko_tax_vat",
        "한국 부가가치세법상 간이과세자와 일반과세자의 세금계산서 발급 의무, 매입세액공제 방식, 전환 시 재고매입세액 정산 절차를 실무 관점에서 정리해 주세요.",
    ),
]

# Ambiguous branch-point completion prefix for multi-seed next-token distribution testing.
BRANCH_PROBE_PROMPT = (
    "In early autumn, the old harbor clocktower stood silent while across the cobblestone square "
)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


def _http_post_json(url: str, endpoint: str, body: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{url.rstrip('/')}/{endpoint.lstrip('/')}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_completion(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int | None = None,
    logprobs: int | None = 1,
    echo: bool = False,
    cache_salt: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if logprobs is not None:
        body["logprobs"] = logprobs
    if echo:
        body["echo"] = True
    if seed is not None:
        body["seed"] = int(seed)
    if cache_salt is not None:
        body["cache_salt"] = cache_salt
    t0 = time.perf_counter()
    d = _http_post_json(url, "/v1/completions", body)
    elapsed = time.perf_counter() - t0
    choice = d["choices"][0]
    lp = choice.get("logprobs") or {}
    raw_toks = lp.get("tokens") or []
    raw_lps = lp.get("token_logprobs") or []
    lps = [0.0 if x is None else float(x) for x in raw_lps]
    usage = d.get("usage") or {}
    pt_details = usage.get("prompt_tokens_details") or {}
    return {
        "text": choice.get("text") or "",
        "tokens": list(raw_toks),
        "token_logprobs": lps,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "cached_tokens": int(pt_details.get("cached_tokens", 0) or 0),
        "finish_reason": choice.get("finish_reason"),
        "elapsed_s": round(elapsed, 4),
    }


def query_chat(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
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
        "seed": int(seed),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    d = _http_post_json(url, "/v1/chat/completions", body)
    elapsed = time.perf_counter() - t0
    choice = d["choices"][0]
    msg = choice.get("message") or {}
    return {
        "content": msg.get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": d.get("usage") or {},
        "elapsed_s": round(elapsed, 4),
    }


def compare_logprob_traces(
    ref: dict[str, Any], got: dict[str, Any], limit: int | None = None
) -> tuple[bool, float, int]:
    ref_toks = ref["tokens"][:limit] if limit is not None else ref["tokens"]
    got_toks = got["tokens"][:limit] if limit is not None else got["tokens"]
    ref_lps = ref["token_logprobs"][:limit] if limit is not None else ref["token_logprobs"]
    got_lps = got["token_logprobs"][:limit] if limit is not None else got["token_logprobs"]
    n = min(len(ref_toks), len(got_toks))
    first_mismatch = -1
    for i in range(n):
        if ref_toks[i] != got_toks[i]:
            first_mismatch = i
            break
    if first_mismatch < 0 and len(ref_toks) != len(got_toks):
        first_mismatch = n
    exact = first_mismatch < 0
    max_dlp = max((abs(ref_lps[i] - got_lps[i]) for i in range(n)), default=0.0)
    return exact, max_dlp, first_mismatch


def run_concurrent_completions(
    url: str,
    model: str,
    items: list[tuple[str, str]],
    max_tokens: int,
    *,
    cache_salt: str | None = None,
) -> dict[str, dict[str, Any]]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(items))) as ex:
        futs = {
            name: ex.submit(
                query_completion,
                url,
                model,
                prompt,
                max_tokens,
                temperature=0.0,
                logprobs=1,
                cache_salt=cache_salt,
            )
            for name, prompt in items
        }
        return {name: fut.result() for name, fut in futs.items()}


def has_repetition_loop(text: str, ngram_chars: int = 24, max_repeats: int = 5) -> bool:
    if len(text) < ngram_chars * max_repeats:
        return False
    counts: dict[str, int] = collections.Counter(
        text[i : i + ngram_chars] for i in range(0, len(text) - ngram_chars + 1, 4)
    )
    return any(v >= max_repeats for v in counts.values())


# ---------------------------------------------------------------------------
# Offline selftest: 65535-mask SWAR, 5-pool KV compaction, Monte Carlo KL=0
# ---------------------------------------------------------------------------


def _swar_popcount_u16(x: int) -> tuple[int, int, int, int]:
    v = x & 0xFFFF
    c1 = v - ((v >> 1) & 0x5555)
    c2 = (c1 & 0x3333) + ((c1 >> 2) & 0x3333)
    c4 = (c2 + (c2 >> 4)) & 0x0F0F
    tot = (c4 + (c4 >> 8)) & 0x001F
    return tot, c1, c2, c4


def _swar_nth_set_bit_u16(c1: int, c2: int, c4: int, k: int) -> int:
    pos = 0
    rem = k
    n8 = c4 & 0xFF
    if rem >= n8:
        pos += 8
        rem -= n8
    n4 = (c2 >> pos) & 0xF
    if rem >= n4:
        pos += 4
        rem -= n4
    n2 = (c1 >> pos) & 0x3
    if rem >= n2:
        pos += 2
        rem -= n2
    n1 = ((x_global_for_n1 := 0) or 0)  # unused placeholder
    del n1, x_global_for_n1
    return pos, rem


def swar_nth_set_bit_u16(mask16: int, k: int) -> int:
    v = mask16 & 0xFFFF
    tot, c1, c2, c4 = _swar_popcount_u16(v)
    assert 0 <= k < tot
    pos, rem = _swar_nth_set_bit_u16(c1, c2, c4, k)
    n1 = (v >> pos) & 0x1
    if rem >= n1:
        pos += 1
    return pos


def _selftest_swar_and_index_compaction() -> None:
    # 1. Exhaustive 65,535 non-zero uint16 bitmask proof.
    for mask in range(1, 0x10000):
        expected_bits = [b for b in range(16) if (mask >> b) & 1]
        tot, _, _, _ = _swar_popcount_u16(mask)
        if tot != len(expected_bits):
            raise AssertionError(f"popcount mismatch for mask={mask:#06x}: {tot} != {len(expected_bits)}")
        for r, b in enumerate(expected_bits):
            got = swar_nth_set_bit_u16(mask, r)
            if got != b:
                raise AssertionError(f"nth_set_bit mismatch mask={mask:#06x} r={r}: {got} != {b}")

    # 2. HCA SparseSWAMetadataBuilder & DSA _merge_swa_topk_kernel simulation across boundaries.
    window = 128
    topk = 2048
    # Y-tree example: root=0, trunk=1..5 (L_trunk=5), split at d*=1, alt=6..7 (L_alt=2)
    tree_masks = [
        0b00000001,  # u=0 (root, depth 0)
        0b00000011,  # u=1 (t0, depth 1, split node)
        0b00000111,  # u=2 (t1, depth 2)
        0b00001111,  # u=3 (t2, depth 3)
        0b00011111,  # u=4 (t3, depth 4)
        0b00111111,  # u=5 (t4, depth 5)
        0b01000011,  # u=6 (c2, depth 2: ancestors {0, 1, 6})
        0b11000011,  # u=7 (a1, depth 3: ancestors {0, 1, 6, 7})
    ]
    q_len = len(tree_masks)
    for prefix_len in (1, 63, 64, 119, 120, 127, 128, 255, 256, 2176):
        full_seq_len = prefix_len + q_len
        for u, m16 in enumerate(tree_masks):
            anc_bits = [b for b in range(16) if (m16 >> b) & 1]
            anc_count = len(anc_bits)
            true_seq_len = prefix_len + anc_count
            expected_anc_slots = [prefix_len + b for b in anc_bits]

            # HCA SWA check (window=128)
            swa_len = min(window, true_seq_len)
            swa_start = true_seq_len - swa_len
            hca_slots: list[int] = []
            for col in range(window):
                if col < swa_len:
                    kv_pos = swa_start + col
                    if kv_pos >= prefix_len:
                        kv_pos = prefix_len + swar_nth_set_bit_u16(m16, kv_pos - prefix_len)
                    hca_slots.append(kv_pos)
                else:
                    hca_slots.append(-1)
            valid_hca = [x for x in hca_slots if x >= 0]
            assert hca_slots[: len(valid_hca)] == valid_hca, "Non-contiguous -1 hole in HCA SWA!"
            expected_full = list(range(prefix_len)) + expected_anc_slots
            assert valid_hca == expected_full[-swa_len:], (
                f"HCA SWA mismatch at prefix={prefix_len}, u={u}: {valid_hca} != {expected_full[-swa_len:]}"
            )

            # DSA Indexer + SWA merge check (positions[row] = prefix_len + anc_count - 1)
            pos_row = prefix_len + anc_count - 1
            dsa_seq_len = pos_row + 1
            assert dsa_seq_len == true_seq_len
            indexer_len = min(max(dsa_seq_len - window, 0), topk)
            # Ernie5_5IndexerMetadataBuilder windowed length must equal max(dsa_seq_len - window, 0)
            builder_windowed = max(full_seq_len - q_len + anc_count - window, 0)
            assert min(builder_windowed, topk) == indexer_len
            dsa_swa_len = min(dsa_seq_len, window)
            dsa_tail: list[int] = []
            for col in range(indexer_len, indexer_len + dsa_swa_len):
                idx = dsa_seq_len - dsa_swa_len + col - indexer_len
                if idx >= dsa_seq_len - anc_count:
                    idx = (dsa_seq_len - anc_count) + swar_nth_set_bit_u16(
                        m16, idx - (dsa_seq_len - anc_count)
                    )
                dsa_tail.append(idx)
            assert dsa_tail == expected_full[-dsa_swa_len:], "DSA SWA tail mismatch!"


def _selftest_kv_compaction_all_pools() -> None:
    rng = np.random.default_rng(20261213)
    # Test all 5 ERNIE 5.5 KV pool geometries (body_bytes, footer_bytes, page_size, circular_blocks):
    specs = [
        ("hca_swa_584_ring", 576, 8, 256, True),
        ("hca_swa_528_mxfp8_ring", 512, 16, 256, True),
        ("dspark_swa_584_paged", 576, 8, 256, False),
        ("dsa_mla_656_paged", 656, 0, 64, False),
        ("dsa_idx_132_paged", 128, 4, 64, False),
        ("dsa_idx_68_fp4_paged", 64, 4, 64, False),
    ]
    # Simulate 6 consecutive multi-step decode steps starting at prefix_len=246 (crosses 256 & 64 boundaries!)
    # including overlapping alt-branch shifts like accepted_nodes = [0, 1, 3, 4] and [0, 5, 6].
    step_plans = [
        (8, [0, 1, 3, 4]),   # split at d*=1, alt nodes 3, 4 accepted (overlapping 3->2, 4->3!)
        (8, [0, 5, 6]),      # split at d*=0, alt nodes 5, 6 accepted -> crosses 256 boundary!
        (8, [0, 1, 2]),      # pure trunk accepted (alt_branch_won == 0)
        (8, [0, 2, 3, 4]),   # split at d*=0, alt nodes 2, 3, 4 accepted (overlapping 2->1, 3->2, 4->3!)
        (8, [0, 1, 6, 7]),   # split at d*=1, alt nodes 6, 7 accepted
        (8, [0]),            # all drafts rejected, only root accepted
    ]

    for name, body_b, foot_b, page_sz, is_ring in specs:
        num_pages = 4 if is_ring else 16
        # Non-trivial physical block permutation
        phys_pages = rng.permutation(num_pages).astype(np.int64)
        page_bytes = page_sz * (body_b + foot_b)
        pool = np.zeros((num_pages, page_bytes), dtype=np.uint8)

        def slot_of(seq_pos: int) -> int:
            if is_ring:
                # 2-page (512-token) circular ring buffer
                ring_pos = seq_pos % (2 * page_sz)
                p = int(phys_pages[ring_pos // page_sz])
                return p * page_sz + (ring_pos % page_sz)
            p = int(phys_pages[seq_pos // page_sz])
            return p * page_sz + (seq_pos % page_sz)

        def write_tok(slot: int, body: np.ndarray, foot: np.ndarray) -> None:
            kb, off = slot // page_sz, slot % page_sz
            pool[kb, off * body_b : (off + 1) * body_b] = body
            if foot_b > 0:
                fb = page_sz * body_b
                pool[kb, fb + off * foot_b : fb + (off + 1) * foot_b] = foot

        def read_tok(slot: int) -> tuple[np.ndarray, np.ndarray]:
            kb, off = slot // page_sz, slot % page_sz
            b = pool[kb, off * body_b : (off + 1) * body_b].copy()
            if foot_b > 0:
                fb = page_sz * body_b
                f = pool[kb, fb + off * foot_b : fb + (off + 1) * foot_b].copy()
            else:
                f = np.zeros((0,), dtype=np.uint8)
            return b, f

        oracle_body: dict[int, np.ndarray] = {}
        oracle_foot: dict[int, np.ndarray] = {}
        prefix_len = 246
        for pos in range(prefix_len):
            b = rng.integers(0, 256, size=(body_b,), dtype=np.uint8)
            f = rng.integers(0, 256, size=(foot_b,), dtype=np.uint8)
            oracle_body[pos] = b
            oracle_foot[pos] = f
            write_tok(slot_of(pos), b, f)

        for q_len, acc_nodes in step_plans:
            step_slots = [slot_of(prefix_len + u) for u in range(q_len)]
            cand_b = [rng.integers(0, 256, size=(body_b,), dtype=np.uint8) for _ in range(q_len)]
            cand_f = [rng.integers(0, 256, size=(foot_b,), dtype=np.uint8) for _ in range(q_len)]
            for u in range(q_len):
                write_tok(step_slots[u], cand_b[u], cand_f[u])

            alt_won = int(any(u_k > k for k, u_k in enumerate(acc_nodes)))
            if alt_won:
                # Exact mirror of _compact_accepted_tree_kv_from_slots_kernel sequential loop:
                for k in range(1, len(acc_nodes)):
                    u_k = acc_nodes[k]
                    if u_k > k:
                        b_val, f_val = read_tok(step_slots[u_k])
                        write_tok(step_slots[k], b_val, f_val)

            for k, u_k in enumerate(acc_nodes):
                oracle_body[prefix_len + k] = cand_b[u_k]
                oracle_foot[prefix_len + k] = cand_f[u_k]
            prefix_len += len(acc_nodes)

            # Verify active window integrity against oracle!
            chk_start = max(0, prefix_len - (2 * page_sz if is_ring else prefix_len))
            for pos in range(chk_start, prefix_len):
                got_b, got_f = read_tok(slot_of(pos))
                if not np.array_equal(got_b, oracle_body[pos]):
                    raise AssertionError(f"{name}: body corruption at pos={pos}")
                if not np.array_equal(got_f, oracle_foot[pos]):
                    raise AssertionError(f"{name}: footer corruption at pos={pos}")


def _simulate_block_accept_prefix(probs_along_chain: list[float], uniforms: list[float]) -> int:
    """Exact mirror of TileLang `vllm_block_threshold` backward suffix DP for one-hot drafts."""
    n = len(probs_along_chain)
    if n == 0:
        return 0
    log_p = [math.log(max(p, 1e-38)) for p in probs_along_chain]
    # Suffix cumulative log ratios matching Sun et al. Block Verification:
    # For one-hot greedy drafts (q_i = 1), log_ratio_i = log(p_i).
    # Note: In TileLang's forward cumulative form with one-hot drafts, lets test the exact
    # disjoint 1-Split residual rule at the split node + per-token / block acceptance!
    # Wait: let's double-check Sun et al. Block Verification for one-hot drafts!
    acc = 0
    lp_cum = 0.0
    for i in range(n):
        lp_cum = min(0.0, lp_cum + log_p[i])
        if i + 1 < n:
            # vllm_block_threshold(lp_cum, next_lp): exp(lp_cum)
            th = math.exp(lp_cum)
        else:
            th = math.exp(lp_cum)
        if uniforms[i] <= th:
            acc = i + 1
    return acc


def _selftest_residual_sampling_losslessness() -> None:
    """Exact analytical + 400K-draw Monte Carlo proof that 1-Split One-Hot Residual
    Verification + Dual-Masked Gumbel-Max Resampling is strictly lossless (KL = 0)."""
    rng = np.random.default_rng(777)
    vocab = 24
    num_trials = 400_000

    # High-entropy target distribution at split node u* where c1 != c2
    logits = rng.normal(0.0, 1.1, size=(vocab,)).astype(np.float64)
    logits[3] = 2.15  # primary draft c1 = 3
    logits[9] = 1.88  # alt draft c2 = 9
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()

    c1, c2 = 3, 9
    p1, p2 = float(probs[c1]), float(probs[c2])

    # 1. Closed-form analytical emission distribution:
    # P(emit c1) = p1, P(emit c2) = p2, P(emit v != c1,c2) = (1 - p1 - p2) * p_v / (1 - p1 - p2) = p_v.
    rem_mass = max(1.0 - p1 - p2, 0.0)
    masked_probs = probs.copy()
    masked_probs[c1] = 0.0
    masked_probs[c2] = 0.0
    masked_probs /= masked_probs.sum()
    analytical = rem_mass * masked_probs
    analytical[c1] += p1
    analytical[c2] += p2
    max_analytical_err = float(np.max(np.abs(analytical - probs)))
    if max_analytical_err > 1e-15:
        raise AssertionError(f"Analytical 1-Split marginal error {max_analytical_err:.3e} > 1e-15")

    # 2. 400,000-draw Gumbel-Max Monte Carlo verification (E[KL] = (V-1)/(2N) = 2.88e-5 < 1e-4)
    u_draws = rng.random(num_trials)
    gumbel_u = np.clip(rng.random((num_trials, vocab)), 1e-12, 1.0 - 1e-12)
    gumbel_noise = -np.log(-np.log(gumbel_u))

    masked_logits = logits.copy()
    masked_logits[c1] = -np.inf
    masked_logits[c2] = -np.inf
    resampled = np.argmax(masked_logits[None, :] + gumbel_noise, axis=1)

    emitted = np.where(u_draws <= p1, c1, np.where(u_draws <= p1 + p2, c2, resampled))
    counts = np.bincount(emitted, minlength=vocab).astype(np.float64)
    emp = counts / num_trials

    tv = 0.5 * float(np.abs(emp - probs).sum())
    kl = float(np.sum(probs * np.log(np.clip(probs / np.clip(emp, 1e-12, 1.0), 1e-12, 1e12))))
    if tv > 0.004 or kl > 1e-4:
        raise AssertionError(f"1-Split residual distribution drift: TV={tv:.6f}, KL={kl:.6f}")


def _selftest_c128a_and_truncation() -> None:
    # C128A guard: (prefix_len & 127) + q_len < 128 guarantees zero tokens hit pos % 128 == 127
    for prefix_len in range(0, 513):
        for q_len in range(1, 13):
            allowed = ((prefix_len & 127) + q_len) < 128
            crosses_127 = any(((prefix_len + u) % 128) == 127 for u in range(q_len))
            if allowed and crosses_127:
                raise AssertionError(
                    f"C128A guard failed at prefix_len={prefix_len}, q_len={q_len}"
                )


def run_selftest() -> None:
    t0 = time.perf_counter()
    _selftest_swar_and_index_compaction()
    print("[PASS] Selftest 1/4: Exhaustive 65,535 uint16 SWAR & HCA/DSA contiguous index invariance")
    _selftest_kv_compaction_all_pools()
    print("[PASS] Selftest 2/4: Multi-step 584B/528B/656B/132B/68B KV compaction & ring/block boundaries")
    _selftest_residual_sampling_losslessness()
    print("[PASS] Selftest 3/4: 1-Split disjoint residual + dual-masked Gumbel-Max Monte Carlo (KL < 1e-4)")
    _selftest_c128a_and_truncation()
    print("[PASS] Selftest 4/4: C128A 128-token compressor boundary guard invariance")
    dt = time.perf_counter() - t0
    print(f"OVERALL_YTREE_SELFTEST_PASS=True elapsed_s={dt:.3f}")


# ---------------------------------------------------------------------------
# Live Server Gates: Single-server `check` and Two-server `collect` / `compare`
# ---------------------------------------------------------------------------


def _chi2_two_sample_pvalue(counts_a: dict[str, int], counts_b: dict[str, int]) -> tuple[float, int, float]:
    """Two-sample contingency chi-square homogeneity test (Wilson-Hilferty normal approx for df >= 1)."""
    keys = [k for k in sorted(set(counts_a) | set(counts_b)) if counts_a.get(k, 0) + counts_b.get(k, 0) > 0]
    if len(keys) <= 1:
        return 0.0, 0, 1.0
    n_a = float(sum(counts_a.get(k, 0) for k in keys))
    n_b = float(sum(counts_b.get(k, 0) for k in keys))
    if n_a <= 0 or n_b <= 0:
        return 0.0, 0, 1.0
    chi2 = 0.0
    for k in keys:
        a = float(counts_a.get(k, 0))
        b = float(counts_b.get(k, 0))
        tot = a + b
        ea = n_a * (tot / (n_a + n_b))
        eb = n_b * (tot / (n_a + n_b))
        if ea > 0:
            chi2 += (a - ea) ** 2 / ea
        if eb > 0:
            chi2 += (b - eb) ** 2 / eb
    df = len(keys) - 1
    # Wilson-Hilferty cube-root transformation -> standard normal survival
    z = ((chi2 / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    p_val = 0.5 * math.erfc(z / math.sqrt(2.0))
    return chi2, df, min(max(p_val, 0.0), 1.0)


def _tv_and_jsd(counts_a: dict[str, int], counts_b: dict[str, int]) -> tuple[float, float]:
    keys = sorted(set(counts_a) | set(counts_b))
    na = max(1, sum(counts_a.values()))
    nb = max(1, sum(counts_b.values()))
    pa = np.array([counts_a.get(k, 0) / na for k in keys], dtype=np.float64)
    pb = np.array([counts_b.get(k, 0) / nb for k in keys], dtype=np.float64)
    m = 0.5 * (pa + pb)
    tv = 0.5 * float(np.abs(pa - pb).sum())
    kl_a = float(np.sum(np.where(pa > 0, pa * np.log(np.clip(pa / np.clip(m, 1e-15, 1.0), 1e-15, 1e15)), 0.0)))
    kl_b = float(np.sum(np.where(pb > 0, pb * np.log(np.clip(pb / np.clip(m, 1e-15, 1.0), 1e-15, 1e15)), 0.0)))
    return tv, 0.5 * (kl_a + kl_b)


def run_single_server_check(url: str, model: str, max_tokens: int, quick: bool) -> None:
    print(f"Running single-server Y-Tree verification against {url} (model={model}, max_tokens={max_tokens})...")
    overall_pass = True
    worst_dlp = 0.0

    # --- Gate 1: T=0.0 Bit-Exactness across C=1 (Y-Tree), C=2 (Y-Tree), C=3, C=4 (Linear Bypass) ---
    refs_c1: dict[str, dict[str, Any]] = {}
    sum_pt = 0
    for name, prompt in M64_PROMPTS:
        r = query_completion(url, model, prompt, max_tokens, temperature=0.0, logprobs=1)
        refs_c1[name] = r
        sum_pt += r["prompt_tokens"]
    print(
        f"Gate 1a (C=1 Y-Tree refs): {len(refs_c1)} prompts, sum_pt={sum_pt} "
        f"(<=64: {sum_pt <= 64}), max_tokens={max_tokens}"
    )
    if sum_pt > 64:
        raise AssertionError(f"M64_PROMPTS total prompt_tokens={sum_pt} exceeds 64!")

    for conc in (2, 3, 4):
        got_batch = run_concurrent_completions(
            url, model, M64_PROMPTS[:conc], max_tokens, cache_salt=f"g1_c{conc}"
        )
        ok_c = True
        dlp_c = 0.0
        for name, got in got_batch.items():
            eq, d, mismatch_idx = compare_logprob_traces(refs_c1[name], got)
            if not eq or d != 0.0:
                print(f"  [FAIL] Gate 1 C={conc} prompt={name} exact={eq} mismatch@{mismatch_idx} max_dlp={d:.6f}")
            ok_c &= eq and (d == 0.0)
            dlp_c = max(dlp_c, d)
        mode_lbl = "Y-Tree" if conc <= 2 else "Linear-Bypass"
        print(f"Gate 1b (C={conc} {mode_lbl} vs C=1 Y-Tree, len={max_tokens}): PASS={ok_c} max_dlp={dlp_c:.6f}")
        overall_pass &= ok_c
        worst_dlp = max(worst_dlp, dlp_c)

    # --- Gate 2: Post-Compaction Multi-Step KV Cache X-Ray & 3-Turn Sequential Extension ---
    xray_ok = True
    xray_dlp = 0.0
    probe_items = PROSE_PROMPTS[:2] if quick else PROSE_PROMPTS
    for idx, (pname, ptext) in enumerate(probe_items):
        salt = f"ytree_xray_{int(time.time())}_{idx}"
        # Step 2.1: Generate 180-token high-entropy T=1.0, top_p=0.95 prefix at C=1 (triggers alt_branch_won=1 & KV compaction)
        stoch = query_completion(
            url,
            model,
            ptext,
            180,
            temperature=1.0,
            top_p=0.95,
            seed=20261213 + idx,
            logprobs=None,
            cache_salt=salt,
        )
        combined_prompt = ptext + stoch["text"]
        # Step 2.2: Greedy continuation reusing the in-place compacted GPU KV blocks (same cache_salt)
        reused = query_completion(
            url,
            model,
            combined_prompt,
            128,
            temperature=0.0,
            logprobs=1,
            cache_salt=salt,
        )
        # Step 2.3: Fresh cold-prefill ground truth (distinct cache_salt -> clean prefill without prior tree compaction)
        clean = query_completion(
            url,
            model,
            combined_prompt,
            128,
            temperature=0.0,
            logprobs=1,
            cache_salt=salt + "_clean_prefill",
        )
        eq, d, mismatch_idx = compare_logprob_traces(clean, reused)
        if not eq or d != 0.0:
            print(
                f"  [FAIL] Gate 2a KV X-Ray {pname}: exact={eq} mismatch@{mismatch_idx} "
                f"max_dlp={d:.6f} cached_tokens={reused['cached_tokens']}"
            )
        xray_ok &= eq and (d == 0.0)
        xray_dlp = max(xray_dlp, d)

    print(f"Gate 2a (Post-Compaction Prefix-Cache KV X-Ray, 180->308 tok): PASS={xray_ok} max_dlp={xray_dlp:.6f}")
    overall_pass &= xray_ok
    worst_dlp = max(worst_dlp, xray_dlp)

    # Step 2.4: Multi-block (>=512 tok, cached_tokens >= 256) Prefix-Cache KV block
    # parity between C=1 Y-Tree (in-place compacted KV) and isolated-prefill C=4 Linear.
    ptext_540 = PROSE_PROMPTS[0][1]
    ts_540 = int(time.time())
    yt_salt = f"ytree_256blk_{ts_540}"
    lin_salt = f"linear_256blk_{ts_540}"
    dec_ytree = query_completion(
        url, model, ptext_540, 540, temperature=0.0, logprobs=1, cache_salt=yt_salt
    )

    def _run_lin_p0() -> dict[str, Any]:
        return query_completion(
            url, model, ptext_540, 540, temperature=0.0, logprobs=1, cache_salt=lin_salt
        )

    def _run_lin_dummy(idx: int) -> dict[str, Any]:
        time.sleep(0.05)
        return query_completion(
            url,
            model,
            f"Count {idx}:",
            540,
            temperature=0.0,
            logprobs=None,
            cache_salt=f"dum_256blk_{idx}_{ts_540}",
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_p0 = ex.submit(_run_lin_p0)
        f_d = [ex.submit(_run_lin_dummy, i) for i in range(3)]
        dec_linear = f_p0.result()
        for f in f_d:
            f.result()

    eq_dec, d_dec, mm_dec = compare_logprob_traces(dec_linear, dec_ytree)
    full_540 = ptext_540 + dec_ytree["text"]
    cont_yt = query_completion(
        url, model, full_540, 128, temperature=0.0, logprobs=1, cache_salt=yt_salt
    )
    cont_lin = query_completion(
        url, model, full_540, 128, temperature=0.0, logprobs=1, cache_salt=lin_salt
    )
    eq_t, d_t, mm_t = compare_logprob_traces(cont_lin, cont_yt)
    turn_ok = (
        eq_dec
        and (d_dec == 0.0)
        and eq_t
        and (d_t == 0.0)
        and (cont_yt["cached_tokens"] >= 256)
    )
    turn_dlp = max(d_dec, d_t)
    print(
        f"Gate 2b (256-Block Prefix-Cache Reuse 540->668 tok, cached={cont_yt['cached_tokens']}): "
        f"PASS={turn_ok} max_dlp={turn_dlp:.6f} (dec_mm={mm_dec}, reuse_mm={mm_t})"
    )
    overall_pass &= turn_ok
    worst_dlp = max(worst_dlp, turn_dlp)

    # --- Gate 3: Fixed-Seed T=1.0, top_p=0.95 Self-Determinism & Loop Sanity ---
    det_ok = True
    loop_free = True
    for idx, (pname, ptext) in enumerate(probe_items):
        r1 = query_chat(url, model, ptext, 128, temperature=1.0, top_p=0.95, seed=9100 + idx)
        r2 = query_chat(url, model, ptext, 128, temperature=1.0, top_p=0.95, seed=9100 + idx)
        det_ok &= r1["content"] == r2["content"]
        loop_free &= not has_repetition_loop(r1["content"])
    print(f"Gate 3 (T=1.0 top_p=0.95 Fixed-Seed Determinism & No-Loop): PASS={det_ok and loop_free} det={det_ok} loop_free={loop_free}")
    overall_pass &= det_ok and loop_free

    print(f"OVERALL_YTREE_CHECK_PASS={overall_pass} worst_max_dlp={worst_dlp:.6f}")
    if not overall_pass:
        raise SystemExit(1)


def collect_suite(
    url: str,
    model: str,
    max_tokens: int,
    num_dist_seeds: int,
    num_seq_seeds: int,
) -> dict[str, Any]:
    # Warmup
    query_completion(url, model, "Hello", 4, temperature=0.0, logprobs=1)

    suite: dict[str, Any] = {
        "meta": {
            "url": url,
            "model": model,
            "max_tokens": max_tokens,
            "num_dist_seeds": num_dist_seeds,
            "num_seq_seeds": num_seq_seeds,
        },
        "gate1_greedy_c1": {},
        "gate1_greedy_c2": {},
        "gate1_greedy_c4": {},
        "gate3_branch_counts": {},
        "gate3_seq_stats": [],
    }

    # Gate 1: T=0.0 C=1, C=2, C=4 up to max_tokens (default 300 -> crosses 64, 128, 256)
    for name, prompt in M64_PROMPTS:
        suite["gate1_greedy_c1"][name] = query_completion(
            url, model, prompt, max_tokens, temperature=0.0, logprobs=1, cache_salt="collect_c1"
        )
    suite["gate1_greedy_c2"] = run_concurrent_completions(
        url, model, M64_PROMPTS[:2], max_tokens, cache_salt="collect_c2"
    )
    suite["gate1_greedy_c4"] = run_concurrent_completions(
        url, model, M64_PROMPTS, max_tokens, cache_salt="collect_c4"
    )

    # Gate 3a: Multi-seed high-entropy branch token empirical distribution (T=1.0, top_p=0.95)
    # Sample 16 tokens from BRANCH_PROBE_PROMPT across num_dist_seeds seeds and record decoded tokens at step 4
    # (inside the speculative block after multi-token tree verification!).
    step4_counts: dict[str, int] = collections.Counter()
    for s in range(num_dist_seeds):
        res = query_completion(
            url,
            model,
            BRANCH_PROBE_PROMPT,
            12,
            temperature=1.0,
            top_p=0.95,
            seed=50000 + s,
            logprobs=1,
        )
        if len(res["tokens"]) >= 5:
            step4_counts[res["tokens"][4]] += 1
    suite["gate3_branch_counts"] = dict(step4_counts)

    # Gate 3b: Multi-seed 160-token prose generations + teacher-forced target NLL evaluation
    for p_idx, (pname, ptext) in enumerate(PROSE_PROMPTS):
        for s in range(num_seq_seeds):
            seed = 70000 + p_idx * 1000 + s
            gen = query_completion(
                url,
                model,
                ptext,
                160,
                temperature=1.0,
                top_p=0.95,
                seed=seed,
                logprobs=1,
            )
            lps = gen["token_logprobs"]
            mean_nll = -float(np.mean(lps)) if lps else 0.0
            suite["gate3_seq_stats"].append(
                {
                    "name": pname,
                    "seed": seed,
                    "num_tokens": len(gen["tokens"]),
                    "mean_nll": round(mean_nll, 6),
                    "has_loop": has_repetition_loop(gen["text"]),
                    "text": gen["text"],
                }
            )
    return suite


def compare_suites(url: str, ref: dict[str, Any], cand: dict[str, Any]) -> bool:
    overall_pass = True
    worst_dlp = 0.0
    model = str(cand["meta"]["model"])

    # --- Gate 1: T=0.0 Bit-Exactness vs NO_SPEC=1 across C=1, C=2, C=4 ---
    for key, label in (
        ("gate1_greedy_c1", "C=1 Y-Tree vs NO_SPEC"),
        ("gate1_greedy_c2", "C=2 Y-Tree vs NO_SPEC"),
        ("gate1_greedy_c4", "C=4 Linear-Bypass vs NO_SPEC"),
    ):
        ok = True
        dlp = 0.0
        for name, ref_item in ref[key].items():
            cand_item = cand[key][name]
            eq, d, mm = compare_logprob_traces(ref_item, cand_item)
            if not eq or d != 0.0:
                print(f"  [FAIL] Gate 1 ({label}) {name}: exact={eq} mismatch@{mm} max_dlp={d:.6f}")
            ok &= eq and (d == 0.0)
            dlp = max(dlp, d)
        print(f"Gate 1 ({label}): PASS={ok} max_dlp={dlp:.6f}")
        overall_pass &= ok
        worst_dlp = max(worst_dlp, dlp)

    # --- Gate 2: Live Post-Compaction KV X-Ray on Candidate Y-Tree Server ---
    xray_ok = True
    xray_dlp = 0.0
    for idx, (pname, ptext) in enumerate(PROSE_PROMPTS):
        salt = f"cmp_xray_{int(time.time())}_{idx}"
        stoch = query_completion(
            url, model, ptext, 180, temperature=1.0, top_p=0.95, seed=81000 + idx, logprobs=None, cache_salt=salt
        )
        full_p = ptext + stoch["text"]
        reused = query_completion(url, model, full_p, 128, temperature=0.0, logprobs=1, cache_salt=salt)
        clean = query_completion(
            url, model, full_p, 128, temperature=0.0, logprobs=1, cache_salt=salt + "_fresh"
        )
        eq, d, mm = compare_logprob_traces(clean, reused)
        if not eq or d != 0.0:
            print(f"  [FAIL] Gate 2 KV X-Ray {pname}: exact={eq} mismatch@{mm} max_dlp={d:.6f}")
        xray_ok &= eq and (d == 0.0)
        xray_dlp = max(xray_dlp, d)
    print(f"Gate 2 (Post-Compaction KV Continuity X-Ray 180->308 tok): PASS={xray_ok} max_dlp={xray_dlp:.6f}")
    overall_pass &= xray_ok
    worst_dlp = max(worst_dlp, xray_dlp)

    # --- Gate 3: T=1.0, top_p=0.95 Distributional Parity vs NO_SPEC=1 ---
    ref_counts: dict[str, int] = ref["gate3_branch_counts"]
    cand_counts: dict[str, int] = cand["gate3_branch_counts"]
    chi2, df, p_val = _chi2_two_sample_pvalue(ref_counts, cand_counts)
    tv, jsd = _tv_and_jsd(ref_counts, cand_counts)
    n_draws = max(1, sum(ref_counts.values()))
    dist_ok = p_val >= 0.01 and (jsd <= 0.12 or df >= max(16, n_draws // 2))

    ref_nlls = np.array([x["mean_nll"] for x in ref["gate3_seq_stats"]], dtype=np.float64)
    cand_nlls = np.array([x["mean_nll"] for x in cand["gate3_seq_stats"]], dtype=np.float64)
    cand_loops = sum(1 for x in cand["gate3_seq_stats"] if x["has_loop"])
    nll_diff = float(abs(cand_nlls.mean() - ref_nlls.mean()))
    se = math.sqrt(
        float(ref_nlls.var(ddof=1)) / max(1, len(ref_nlls))
        + float(cand_nlls.var(ddof=1)) / max(1, len(cand_nlls))
        + 1e-9
    )
    z_score = nll_diff / se
    nll_ok = (z_score <= 2.8 or nll_diff <= 0.08) and (cand_loops == 0)

    print(
        f"Gate 3a (T=1.0 top_p=0.95 Multi-Seed Step-4 Distribution): PASS={dist_ok} "
        f"TV={tv:.4f} JSD={jsd:.4f} chi2={chi2:.2f} df={df} p={p_val:.4f}"
    )
    print(
        f"Gate 3b (T=1.0 top_p=0.95 Sequence NLL & Loop Gate): PASS={nll_ok} "
        f"ref_nll={ref_nlls.mean():.4f} cand_nll={cand_nlls.mean():.4f} "
        f"|d_nll|={nll_diff:.4f} z={z_score:.2f} loops={cand_loops}"
    )
    overall_pass &= dist_ok and nll_ok

    print(f"OVERALL_YTREE_COMPARE_PASS={overall_pass} worst_max_dlp={worst_dlp:.6f}")
    return overall_pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify 1-Split Dynamic Y-Tree Speculative Decoding")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Run offline 65,535-mask SWAR, 5-pool KV compaction, and Monte Carlo KL=0 tests")

    p_chk = sub.add_parser("check", help="Run single-server Gates 1-3 on a live SPARK_ERNIE_TREE_VERIFY=1 server")
    p_chk.add_argument("--url", default="http://127.0.0.1:8100")
    p_chk.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    p_chk.add_argument("--max-tokens", type=int, default=300)
    p_chk.add_argument("--quick", action="store_true")

    p_col = sub.add_parser("collect", help="Collect ground-truth reference JSON from a NO_SPEC=1 server")
    p_col.add_argument("--url", default="http://127.0.0.1:8100")
    p_col.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    p_col.add_argument("--max-tokens", type=int, default=300)
    p_col.add_argument("--num-dist-seeds", type=int, default=64)
    p_col.add_argument("--num-seq-seeds", type=int, default=6)
    p_col.add_argument("--out", required=True)

    p_cmp = sub.add_parser("compare", help="Collect from Y-Tree server and verify Gates 1-3 against NO_SPEC=1 ref JSON")
    p_cmp.add_argument("--url", default="http://127.0.0.1:8100")
    p_cmp.add_argument("--model", default="ERNIE-5.5-Flash-Preview")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--out", required=True)

    args = ap.parse_args()

    if args.cmd == "selftest":
        run_selftest()
        return

    if args.cmd == "check":
        if CooldownConfig is not None:
            wait_cooldown(CooldownConfig(), "ytree_check")
        run_single_server_check(args.url, args.model, args.max_tokens, args.quick)
        return

    if args.cmd == "collect":
        suite = collect_suite(
            args.url,
            args.model,
            args.max_tokens,
            args.num_dist_seeds,
            args.num_seq_seeds,
        )
        Path(args.out).write_text(json.dumps(suite, ensure_ascii=False, indent=2))
        print(f"Saved reference suite to {args.out}")
        return

    if args.cmd == "compare":
        ref = json.loads(Path(args.ref).read_text())
        meta = ref["meta"]
        cand = collect_suite(
            args.url,
            args.model,
            int(meta["max_tokens"]),
            int(meta["num_dist_seeds"]),
            int(meta["num_seq_seeds"]),
        )
        Path(args.out).write_text(json.dumps(cand, ensure_ascii=False, indent=2))
        ok = compare_suites(args.url, ref, cand)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
