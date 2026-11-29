# ERNIE-5.5 Recipe Repo Standalone Cleanup Handoff (Option 2)

- **Timestamp**: 2026-11-27 11:48 KST
- **Target repo**: `~/repos/spark-ds41f-ernie` (branch `ernie55`, HEAD `723e6d0e`)
- **Goal**: Strip out the legacy `christopherowen/spark-ds41f` fork artifacts (~450 MB, `experiments/` 438 MB · `.git` 149 MB) and clean up into a standalone recipe repo containing only active ERNIE-5.5 operations, build, and benchmark files (~200 KB).

---

## 1. Current Status & Dependency Verification Results

- **4 unpushed commits** (ahead 4 vs `origin/ernie55`, working tree clean):
  - `5b45e72d` `dev-sync.sh`, `bench_ernie.py`, `tp2.sh` `DEV_TREE`/`MAX_JOBS`
  - `b90fd9ef` TileLang/Triton/CUDA cache persistence
  - `5d986cd3` `quality_gate.py`
  - `723e6d0e` `tp2.sh` defaults (`linear_backend=tilelang`, `8192`, `0.82`, UMA GC)
- **Dependency check passed (0 external references)**:
  - `ernie/Dockerfile`: Uses only the node-installed base image `spark-ds41f:1122` + `vllm/` overlay + `b12x` wheel + `b12x_situ.py`.
  - `ernie/build-dev.sh`: References only `$HOME/repos/vllm-ernie`, `$HOME/repos/silver-brick/.venv/bin/python`, `$HERE/Dockerfile`, and `$HERE/b12x_situ.py`.
  - `ernie/dev-sync.sh`: References only `$HOME/repos/vllm-ernie` and `~/vllm-dev/vllm` on Spark nodes.
  - `ernie/tp2.sh`, `ernie/sync-plugin.sh`: Fully standalone.
  - → **`experiments/` (438 MB), `manifests/` (6.3 MB), `docs/` (2.9 MB), `patches/` (874 KB), `spark_ds41f/` (799 KB), `tests/` (587 KB), `scripts/` (506 KB), `site/`, `releases/`, `config/`, `host/`, `docker/`, and `requirements/` can all be deleted.**

---

## 2. Target Directory Structure (~200 KB)

```text
<recipe-repo>/
├── README.md              # Promoted from ERNIE.md + updated with latest baselines (8K 2,522 tok/s · Decode 56.3 tok/s)
├── LICENSE                # Keep existing Apache-2.0
├── .gitignore             # __pycache__/, *.pyc, .env, *.log, /tmp artifacts, etc.
├── Dockerfile             # Former ernie/Dockerfile
├── b12x_situ.py           # Former ernie/b12x_situ.py
├── build-dev.sh           # Former ernie/build-dev.sh
├── dev-sync.sh            # Former ernie/dev-sync.sh (verify latest BASE_IMAGE tag)
├── tp2.sh                 # Former ernie/tp2.sh
├── sync-plugin.sh         # Former ernie/sync-plugin.sh
├── bench/
│   ├── bench_ernie.py     # Comprehensive prefill/decode benchmark
│   ├── quality_gate.py    # 10-prompt greedy KL/PPL/loop quality gate
│   ├── profile_run.py     # Server-side torch profiler trigger
│   └── trace_top.py       # Profile trace top-kernel aggregator
└── diag/                  # One-off diagnostic tools from initial port (kept for reference)
    ├── fi_dsa_check.py
    ├── fp8_sweep.py
    ├── linear_check.py
    ├── opprof.py
    ├── refdump.py
    ├── sanity.py
    └── trim.py
```

---

## 3. Execution Procedure (Choose One Option)

> [!IMPORTANT]
> **Prerequisite**: Execute **after any active benchmarks/tests finish** so as not to conflict with running `ernie-tp2` containers or the main session's `vllm-ernie` work. Because `ernie-tp2` containers do not mount `~/repos/spark-ds41f-ernie` (they only mount `~/vllm-dev` on the nodes), cleaning up the repo itself will not break the running server.

### Option A — Split into a New Standalone Repo (e.g., `<owner>/spark-ernie55`, `~/repos/spark-ernie55`)
1. **Back up the 4 unpushed commits**:
   - `cd ~/repos/spark-ds41f-ernie && git push origin ernie55` (preserve latest snapshot in the existing fork).
2. **Create new repo & copy files**:
   - `mkdir -p ~/repos/spark-ernie55/{bench,diag}`, copy files according to Section 2 structure, and run `git init -b main`.
   - Update `README.md` with existing `ERNIE.md` content plus latest baselines (`vllm-ernie` `7d939b5ee`, 8K `2,522.5 tok/s`, Decode `56.3 tok/s`, `dPPL +0.11%`, `0/10` loops).
3. **Check path references**:
   - Run `grep -rn "ernie/"` across `build-dev.sh`, `dev-sync.sh`, `tp2.sh`, and `bench/*.py` to find and fix any hardcoded `ernie/` paths.
   - Verify that `BASE_IMAGE` in `dev-sync.sh` and `VLLM_BASE` in `build-dev.sh` match the latest built image.
4. **GitHub push & archive old repo**:
   - `gh repo create <owner>/spark-ernie55 --private` (or confirm visibility with KT) → `git push -u origin main`.
   - After verification, decide whether to delete or archive `~/repos/spark-ds41f-ernie`.

### Option B — Replace with a Clean Orphan `main` in the Existing Repo (`spark-ds41f-ernie`)
1. Preserve existing history as a tag/branch:
   - `git tag archive/ds41f-fork-ernie55 HEAD && git push origin ernie55 archive/ds41f-fork-ernie55`
2. `git checkout --orphan clean-main` → place and commit only Section 2 files → remove `upstream` remote (`git remote remove upstream`) → `git gc --prune=now --aggressive`.
3. Verify and clean up `main` / `ernie55` branches (if a force push is required, instruct KT with the command to run directly).

---

## 4. Completion Verification Checklist

- [ ] `bash -n build-dev.sh dev-sync.sh tp2.sh sync-plugin.sh` syntax passes
- [ ] `python3 -m py_compile b12x_situ.py bench/*.py diag/*.py` syntax passes
- [ ] `./tp2.sh status` works properly (both nodes healthy + `health 200`)
- [ ] `python3 bench/bench_ernie.py --url http://<api-host>:8100` works properly
- [ ] Reflect updated repo path in `silver-brick` docs ([.claude/memory/automation-repos.md]((ops records)), `sessions/2026-11-26-ernie-ds41f-*` porting survey log)
- [ ] Final footprint check: working tree `~200 KB`, `.git` `< 1 MB`
