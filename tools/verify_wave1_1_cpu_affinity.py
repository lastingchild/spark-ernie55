#!/usr/bin/env python3
"""Unit test verifying GB10 20-core CPU affinity isolation for Wave 1.1.

Checks that:
1. GB10 20-core topology (A725 0..4,10..14 @ 2.808 GHz / 512K L2 + X925 5..9,15..19 @ 3.9 GHz / 2048K L2)
   partitions into strictly disjoint single-core roles:
     - proxy_cpus = (19,)          (sparknet-proxy)
     - worker_main_cpus = (18,)    (VLLM::Worker_TP*)
     - engine_core_cpus = (17,)    (VLLM::EngineCore)
     - mesh_worker_cpus = (9,)     (sparknet-mesh)
     - worker_aux_cpus = (5,6,7,8) (OpenMP / gloo / helper threads)
     - api_server_cpus = (0..4, 15, 16)
2. configure_worker_cpu_affinity() rewrites symbolic SPARKNET_ROCE_PROXY_CPU="fast" -> "19"
   AND SPARKNET_ROCE_MESH_WORKER_CPU="fast" -> "9" so _roce_proxy.c never claims CPU 18.
3. apply_worker_thread_affinity() pins sparknet-proxy -> (19,), sparknet-mesh -> (9,),
   worker-main -> (18,), and worker-aux -> (5, 6, 7, 8) with zero overlap.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_cpu_affinity_module():
    if "vllm" not in sys.modules:
        vllm_pkg = types.ModuleType("vllm")
        logger_mod = types.ModuleType("vllm.logger")
        import logging

        logger_mod.init_logger = lambda name: logging.getLogger(name)
        vllm_pkg.logger = logger_mod
        sys.modules["vllm"] = vllm_pkg
        sys.modules["vllm.logger"] = logger_mod
    mod_path = REPO_ROOT / "overlay/vllm/utils/cpu_affinity.py"
    spec = importlib.util.spec_from_file_location("vllm_cpu_affinity_test", mod_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_fake_gb10_sysfs(root: pathlib.Path) -> None:
    fast = {5, 6, 7, 8, 9, 15, 16, 17, 18, 19}
    for cpu in range(20):
        cdir = root / f"cpu{cpu}"
        (cdir / "cpufreq").mkdir(parents=True)
        (cdir / "cache/index2").mkdir(parents=True)
        (cdir / "cache/index3").mkdir(parents=True)
        is_fast = cpu in fast
        (cdir / "cpufreq/cpuinfo_max_freq").write_text(
            "3900000\n" if is_fast else "2808000\n", encoding="utf-8"
        )
        (cdir / "cache/index2/size").write_text(
            "2048K\n" if is_fast else "512K\n", encoding="utf-8"
        )
        cluster = "0-9" if cpu < 10 else "10-19"
        (cdir / "cache/index3/shared_cpu_list").write_text(
            f"{cluster}\n", encoding="utf-8"
        )


class Wave11CpuAffinityTest(unittest.TestCase):
    def test_gb10_disjoint_mesh_and_worker_main_partition(self) -> None:
        ca = _load_cpu_affinity_module()
        with tempfile.TemporaryDirectory() as tmp:
            sysfs = pathlib.Path(tmp) / "sys_cpu"
            _build_fake_gb10_sysfs(sysfs)

            plan = ca.partition_cpu_affinity(
                sysfs_root=sysfs,
                allowed=set(range(20)),
                proxy_cpu_spec="fast",
                mesh_worker_cpu_spec="fast",
            )
            self.assertEqual(plan.proxy_cpus, (19,))
            self.assertEqual(plan.worker_main_cpus, (18,))
            self.assertEqual(plan.engine_core_cpus, (17,))
            self.assertEqual(plan.mesh_worker_cpus, (9,))
            self.assertEqual(plan.worker_aux_cpus, (5, 6, 7, 8))
            self.assertEqual(plan.api_server_cpus, (0, 1, 2, 3, 4, 15, 16))

            # Pairwise disjointness across all worker/proxy/engine roles
            roles = [
                set(plan.proxy_cpus),
                set(plan.worker_main_cpus),
                set(plan.mesh_worker_cpus),
                set(plan.worker_aux_cpus),
                set(plan.engine_core_cpus),
                set(plan.api_server_cpus),
            ]
            for i in range(len(roles)):
                for j in range(i + 1, len(roles)):
                    self.assertEqual(roles[i] & roles[j], set(), f"overlap {i} vs {j}")

            # Verify configure_worker_cpu_affinity rewrites BOTH symbolic env vars
            env = {
                "VLLM_ROCE_CPU_AFFINITY": "1",
                "VLLM_CONTAINER_CPUSET": "0-19",
                "SPARKNET_ROCE_PROXY_CPU": "fast",
                "SPARKNET_ROCE_MESH_WORKER_CPU": "fast",
            }
            calls: list[tuple[int, set[int]]] = []
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                os, "sched_setaffinity", side_effect=lambda pid, s: calls.append((pid, set(s)))
            ):
                cfg_plan = ca.configure_worker_cpu_affinity(sysfs_root=sysfs)
                self.assertIsNotNone(cfg_plan)
                self.assertEqual(os.environ["SPARKNET_ROCE_PROXY_CPU"], "19")
                self.assertEqual(os.environ["SPARKNET_ROCE_MESH_WORKER_CPU"], "9")

                # Simulate /proc/self/task with worker-main, sparknet-proxy, sparknet-mesh, gloo
                troot = pathlib.Path(tmp) / "task"
                for tid, comm in (
                    (1001, "VLLM::Worker_TP"),
                    (1002, "sparknet-proxy"),
                    (1003, "sparknet-mesh"),
                    (1004, "gloo_tcp_loop"),
                ):
                    td = troot / str(tid)
                    td.mkdir(parents=True)
                    (td / "comm").write_text(f"{comm}\n", encoding="utf-8")

                calls.clear()
                applied = ca.apply_worker_thread_affinity(
                    cfg_plan, sysfs_root=sysfs, task_root=troot, main_tid=1001
                )
                self.assertEqual(applied["worker-main:1001"], (18,))
                self.assertEqual(applied["sparknet-proxy:1002"], (19,))
                self.assertEqual(applied["sparknet-mesh:1003"], (9,))
                self.assertEqual(applied["gloo_tcp_loop:1004"], (5, 6, 7, 8))


if __name__ == "__main__":
    unittest.main()
