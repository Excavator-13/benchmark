"""RTX 4060 / CUDA 确定性 EvolveGCN-H 前向/反向、显存统计与中断恢复一致性冒烟测试。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from benchmark.evolvegcn_h_comparison import (
    checkpoints,
    checks,
    data as ev_data,
    engine as ev_engine,
    graph as ev_graph,
    model as ev_model,
    protocol,
    runner,
)

from benchmark.evolvegcn_h_comparison.tests.fixtures import write_plan_json, write_synthetic_parquet_pair


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU is required for CUDA deterministic smoke test")
class CudaDeterministicSmokeTests(unittest.TestCase):
    def test_cuda_deterministic_modes_peak_memory_and_resume_equivalence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            checkpoints.os, "fsync", lambda _fd: None
        ):
            tmp = Path(tmpdir)
            pair = write_synthetic_parquet_pair(
                tmp / "data", dataset="region", contexts=(0, 1), skills_per_ctx=8
            )
            ledger_path = tmp / "cuda_ledger.json"

            # 三种 graph_mode 均可确定性在 CUDA float32 上执行，记录峰值显存与关闭 TF32
            for mode_name, s_seed in (("real", None), ("no_edge", None), ("shuffled", 0)):
                p_path = write_plan_json(
                    tmp / f"plan_{mode_name}.json",
                    dataset="region",
                    graph_mode=mode_name,
                    learning_rates=(0.01,) if mode_name != "real" else (0.001, 0.01),
                )
                r1 = runner.run_fit(
                    {
                        "plan": str(p_path),
                        "tier_id": "500",
                        "purpose": "development",
                        "ledger_path": str(ledger_path),
                        "allow_create_ledger": True,
                        "output_dir": str(tmp / f"cuda_{mode_name}_a"),
                        "seed": 0,
                        "lr": 0.01,
                        "repeat_role": "a",
                        "graph_mode": mode_name,
                        "shuffle_seed": s_seed,
                        "device": "cuda",
                        "demand_path": str(pair["demand_path"]),
                        "graph_path": str(pair["graph_path"]),
                        "require_published_shape": False,
                    }
                )
                r2 = runner.run_fit(
                    {
                        "plan": str(p_path),
                        "tier_id": "500",
                        "purpose": "development",
                        "ledger_path": str(ledger_path),
                        "output_dir": str(tmp / f"cuda_{mode_name}_b"),
                        "seed": 0,
                        "lr": 0.01,
                        "repeat_role": "b",
                        "graph_mode": mode_name,
                        "shuffle_seed": s_seed,
                        "device": "cuda",
                        "demand_path": str(pair["demand_path"]),
                        "graph_path": str(pair["graph_path"]),
                        "require_published_shape": False,
                    }
                )
                self.assertEqual(r1["parameter_count"], 315)
                comp = checks.compare_runs(Path(r1["run_dir"]), Path(r2["run_dir"]))
                self.assertTrue(comp["passed"], comp)
                self.assertEqual(comp["validation_prediction_max_abs_diff"], 0.0)

                m_doc = checks.load_run_evidence(Path(r1["run_dir"]))["metrics"]
                cuda_mem = m_doc["cuda_memory"]
                self.assertGreater(cuda_mem["max_memory_allocated_bytes"], 0)
                self.assertGreater(cuda_mem["max_memory_reserved_bytes"], 0)
                env_doc = checks.load_run_evidence(Path(r1["run_dir"]))["provenance"]["environment"]
                self.assertFalse(env_doc["cuda"]["matmul_allow_tf32"])
                self.assertFalse(env_doc["cuda"]["cudnn_allow_tf32"])
                self.assertIn(os.environ.get("CUBLAS_WORKSPACE_CONFIG"), {":4096:8", ":16:8"})

            # CUDA epoch 边界中断恢复与从头连续执行一致性校验
            p_real = tmp / "plan_real.json"

            def _pause_after_250(traj: ev_engine.Trajectory) -> None:
                if traj.completed_epoch >= 250:
                    raise ev_engine.PauseRequest("test_cuda_mid_pause")

            paused = runner.run_fit(
                {
                    "plan": str(p_real),
                    "tier_id": "500",
                    "purpose": "development",
                    "ledger_path": str(ledger_path),
                    "output_dir": str(tmp / "cuda_real_paused"),
                    "seed": 0,
                    "lr": 0.01,
                    "repeat_role": "a",
                    "device": "cuda",
                    "demand_path": str(pair["demand_path"]),
                    "graph_path": str(pair["graph_path"]),
                    "require_published_shape": False,
                    "hooks": ev_engine.Hooks(after_epoch=_pause_after_250),
                }
            )
            self.assertTrue(paused["paused"])
            self.assertEqual(paused["completed_epoch"], 250)

            resumed = runner.run_resume(
                {
                    "plan": str(p_real),
                    "tier_id": "500",
                    "purpose": "development",
                    "ledger_path": str(ledger_path),
                    "parent_dir": str(paused["run_dir"]),
                    "output_dir": str(tmp / "cuda_real_resumed"),
                    "demand_path": str(pair["demand_path"]),
                    "graph_path": str(pair["graph_path"]),
                    "require_published_shape": False,
                }
            )
            self.assertEqual(resumed["completed_epoch"], 500)
            self.assertFalse(resumed["paused"])

            # 与前面从头一次跑完 500 轮的 cuda_real_a 比较验证 MAE 差与预测一致性
            ev_cont = checks.load_run_evidence(tmp / "cuda_real_a")
            ev_res = checks.load_run_evidence(Path(resumed["run_dir"]))
            diff = abs(
                float(ev_cont["validation_metrics"]["best"]["MAE"])
                - float(ev_res["validation_metrics"]["best"]["MAE"])
            )
            self.assertLessEqual(diff, 1e-6)
