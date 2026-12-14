"""阶段化筛选、readiness 门、按需对照触发、continuation、测试隔离、脱机检查与账本隔离测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from benchmark.evolvegcn_h_comparison import (
    checkpoints,
    checks,
    data as ev_data,
    diagnostics,
    plan as ev_plan,
    protocol,
    recovery,
    report as ev_report,
    resources,
    runner,
    selection,
)

from benchmark.evolvegcn_h_comparison.tests.fixtures import REPO_ROOT, write_plan_json, write_synthetic_parquet_pair


class StagedFlowAndIsolationTests(unittest.TestCase):
    def test_end_to_end_staged_flow_gates_control_trigger_and_offline_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pair = write_synthetic_parquet_pair(tmp / "data", dataset="region", contexts=(0, 1), skills_per_ctx=8)
            plan_two_tier = write_plan_json(
                tmp / "plan_real.json",
                dataset="region",
                graph_mode="real",
                learning_rates=(0.001, 0.01),
                tiers=[
                    {
                        "id": "500",
                        "epochs": 500,
                        "diagnostic_epochs": [10, 50, 100, 200, 300, 400, 500],
                        "tail_start_epoch": 400,
                        "tail_end_epoch": 500,
                    },
                    {
                        "id": "800",
                        "epochs": 800,
                        "diagnostic_epochs": [10, 50, 100, 200, 300, 400, 500, 640, 800],
                        "tail_start_epoch": 640,
                        "tail_end_epoch": 800,
                    },
                ],
            )
            ledger_path = tmp / "ledger.json"

            # 1. preflight（含开发账本创建）
            pre = runner.run_preflight(
                {
                    "plan": str(plan_two_tier),
                    "tier_id": "500",
                    "purpose": "development",
                    "ledger_path": str(ledger_path),
                    "demand_path": str(pair["demand_path"]),
                    "graph_path": str(pair["graph_path"]),
                    "require_published_shape": False,
                    "output_dir": str(tmp / "preflight_out"),
                }
            )
            self.assertFalse(pre["test_labels_used"])
            self.assertTrue(ledger_path.is_file())

            # 2. 确认 fit/select/diagnose 全程绝对不触发 DemandDataAdapter.report_arrays（测试哨兵）
            def _forbid_report_arrays(*args, **kwargs):
                raise AssertionError("report_arrays must never be accessed prior to unlocked report!")

            with mock.patch.object(
                ev_data.DemandDataAdapter, "report_arrays", side_effect=_forbid_report_arrays
            ), mock.patch.object(checkpoints.os, "fsync", lambda _fd: None):
                # seed 0 候选筛选（两个学习率 0.001 与 0.01）
                cand_001 = runner.run_fit(
                    {
                        "plan": str(plan_two_tier),
                        "tier_id": "500",
                        "purpose": "development",
                        "ledger_path": str(ledger_path),
                        "output_dir": str(tmp / "cand_lr001"),
                        "seed": 0,
                        "lr": 0.001,
                        "repeat_role": "a",
                        "demand_path": str(pair["demand_path"]),
                        "graph_path": str(pair["graph_path"]),
                        "require_published_shape": False,
                    }
                )
                cand_01 = runner.run_fit(
                    {
                        "plan": str(plan_two_tier),
                        "tier_id": "500",
                        "purpose": "development",
                        "ledger_path": str(ledger_path),
                        "output_dir": str(tmp / "cand_lr01"),
                        "seed": 0,
                        "lr": 0.01,
                        "repeat_role": "a",
                        "demand_path": str(pair["demand_path"]),
                        "graph_path": str(pair["graph_path"]),
                        "require_published_shape": False,
                    }
                )
                sel = runner.run_select(
                    {
                        "candidates": [cand_01["run_dir"], cand_001["run_dir"]],
                        "output_dir": str(tmp / "sel_out"),
                        "purpose": "development",
                        "ledger_path": str(ledger_path),
                    }
                )
                chosen_lr = float(sel["selected_learning_rate"])
                winner_dir = Path(sel["winner_as_a"]["run_dir"])

                # 运行 seed 1, 2 的 a 以及 0, 1, 2 的 b
                a_dirs = {0: winner_dir}
                for seed in (1, 2):
                    res = runner.run_fit(
                        {
                            "plan": str(plan_two_tier),
                            "tier_id": "500",
                            "purpose": "development",
                            "ledger_path": str(ledger_path),
                            "output_dir": str(tmp / f"run_a_s{seed}"),
                            "seed": seed,
                            "lr": chosen_lr,
                            "repeat_role": "a",
                            "demand_path": str(pair["demand_path"]),
                            "graph_path": str(pair["graph_path"]),
                            "require_published_shape": False,
                        }
                    )
                    a_dirs[seed] = Path(res["run_dir"])

                # 未跑完 b 之前尝试正式 report 必须被拒绝
                with self.assertRaises(ev_report.ReportError):
                    ev_report.build_test_report(
                        selection_path=Path(sel["selection_path"]),
                        a_dirs=a_dirs,
                        b_dirs={},
                        output_dir=tmp / "premature_report",
                        demand_path=pair["demand_path"],
                        graph_path=pair["graph_path"],
                        require_published_shape=False,
                    )

                # 先跑完 b 组 0, 1, 2
                b_dirs = {}
                for seed in (0, 1, 2):
                    res = runner.run_fit(
                        {
                            "plan": str(plan_two_tier),
                            "tier_id": "500",
                            "purpose": "development",
                            "ledger_path": str(ledger_path),
                            "output_dir": str(tmp / f"run_b_s{seed}"),
                            "seed": seed,
                            "lr": chosen_lr,
                            "repeat_role": "b",
                            "demand_path": str(pair["demand_path"]),
                            "graph_path": str(pair["graph_path"]),
                            "require_published_shape": False,
                        }
                    )
                    b_dirs[seed] = Path(res["run_dir"])

                # 诊断与按需触发判断（传入接近/优于阈值与显著落后阈值两种 GRU 参考）
                evolve_mean_mse = float(
                    np.mean([
                        checks.load_run_evidence(a_dirs[s])["validation_metrics"]["best"]["MSE"]
                        for s in (0, 1, 2)
                    ])
                )
                last_val_mse = float(
                    checks.load_run_evidence(a_dirs[0])["baselines"]["scores"]["LastValue"]["MSE"]
                )
                gru_close_json = tmp / "gru_close.json"
                gru_close_json.write_text(
                    json.dumps({"validation_MSE": evolve_mean_mse}), encoding="utf-8"
                )
                diag_close = runner.run_diagnose(
                    {
                        "selection": sel["selection_path"],
                        "a_runs": a_dirs,
                        "b_runs": b_dirs,
                        "gru_reference": str(gru_close_json),
                        "purpose": "development",
                        "ledger_path": str(ledger_path),
                    }
                )
                self.assertTrue(diag_close["learning_ready"], diag_close)
                self.assertFalse(diag_close["test_labels_used"])
                trig_close = diag_close["control_trigger"]
                self.assertIn(trig_close["best_reference_model"], {"LastValue", "GRU"})
                self.assertEqual(trig_close["triggered"], trig_close["gap_within_threshold"])

                # GRU 比 EvolveGCN-H 与 LastValue 均好 75% 时，确认选择 GRU 为最优参考且不触发对照
                diag_far = runner.run_diagnose(
                    {
                        "selection": sel["selection_path"],
                        "a_runs": a_dirs,
                        "b_runs": b_dirs,
                        "gru_reference": min(evolve_mean_mse, last_val_mse) * 0.25,
                        "purpose": "development",
                        "ledger_path": str(ledger_path),
                    }
                )
                self.assertTrue(diag_far["learning_ready"])
                self.assertEqual(diag_far["control_trigger"]["best_reference_model"], "GRU")
                self.assertFalse(diag_far["control_trigger"]["triggered"])

            # 3. 完整就绪后正式解锁 report
            rep = runner.run_report(
                {
                    "selection": sel["selection_path"],
                    "a_runs": a_dirs,
                    "b_runs": b_dirs,
                    "output_dir": str(tmp / "final_report"),
                    "purpose": "development",
                    "ledger_path": str(ledger_path),
                    "demand_path": str(pair["demand_path"]),
                    "graph_path": str(pair["graph_path"]),
                    "require_published_shape": False,
                }
            )
            self.assertTrue(rep["recompute"]["passed"])
            self.assertLessEqual(rep["recompute"]["max_abs_diff"], 1e-12)
            self.assertIn("covered_nonself_neighbor", rep["report"]["test_metrics"]["coverage_groups"])
            self.assertIn("LastValue", rep["report"]["test_metrics"]["baseline_comparisons"])
            self.assertIn("SharedRidge", rep["report"]["test_metrics"]["baseline_comparisons"])

            # 4. 续训 500 -> 800（parent-linked continuation）以及跨 graph_mode 拒绝
            with mock.patch.object(checkpoints.os, "fsync", lambda _fd: None):
                cont_800 = runner.run_resume(
                    {
                        "plan": str(plan_two_tier),
                        "tier_id": "800",
                        "purpose": "development",
                        "parent_dir": str(a_dirs[0]),
                        "output_dir": str(tmp / "resume_800"),
                        "demand_path": str(pair["demand_path"]),
                        "graph_path": str(pair["graph_path"]),
                        "require_published_shape": False,
                    }
                )
                self.assertEqual(cont_800["completed_epoch"], 800)
                self.assertEqual(cont_800["state"], "completed")

                plan_no_edge = write_plan_json(
                    tmp / "plan_no_edge.json",
                    dataset="region",
                    graph_mode="no_edge",
                    learning_rates=(chosen_lr,),
                )
                with self.assertRaises(recovery.RecoveryError):
                    runner.run_resume(
                        {
                            "plan": str(plan_no_edge),
                            "tier_id": "500",
                            "purpose": "development",
                            "parent_dir": str(a_dirs[0]),
                            "output_dir": str(tmp / "bad_resume"),
                            "demand_path": str(pair["demand_path"]),
                            "graph_path": str(pair["graph_path"]),
                            "require_published_shape": False,
                        }
                    )

                # 5. 运行 shuffled 0, 1, 2 (seed=0) 并通过子进程断开源文件及禁止 torch/PyG/pandas 导入检验离线 CLI
                shuf_dirs = []
                for s_seed in (0, 1, 2):
                    p_shuf = write_plan_json(
                        tmp / f"plan_shuf_{s_seed}.json",
                        dataset="region",
                        graph_mode="shuffled",
                        learning_rates=(chosen_lr,),
                    )
                    r_shuf = runner.run_fit(
                        {
                            "plan": str(p_shuf),
                            "tier_id": "500",
                            "purpose": "development",
                            "ledger_path": str(ledger_path),
                            "output_dir": str(tmp / f"shuf_s{s_seed}"),
                            "seed": 0,
                            "lr": chosen_lr,
                            "graph_mode": "shuffled",
                            "shuffle_seed": s_seed,
                            "reference_selection": sel["selection_path"],
                            "demand_path": str(pair["demand_path"]),
                            "graph_path": str(pair["graph_path"]),
                            "require_published_shape": False,
                        }
                    )
                    shuf_dirs.append(Path(r_shuf["run_dir"]))

            # 删掉原始 Parquet 后，封锁 torch/pyg/pandas 在纯 NumPy 环境下跑 CLI recompute, compare, summarize-shuffled
            pair["demand_path"].unlink()
            pair["graph_path"].unlink()

            rec_out = tmp / "offline_recompute.json"
            cmp_out = tmp / "offline_compare.json"
            shf_out = tmp / "offline_shuffled_summary.json"
            for cli_args in (
                ["recompute", "--run-dir", str(rep["run_dir"]), "--output", str(rec_out)],
                ["compare", "--run-a", str(a_dirs[0]), "--run-b", str(b_dirs[0]), "--output", str(cmp_out)],
                ["summarize-shuffled", "--run-dirs", *(str(d) for d in shuf_dirs), "--output", str(shf_out)],
            ):
                script = "\n".join(
                    [
                        "import builtins, sys",
                        "real_import = builtins.__import__",
                        "banned = {'torch', 'torch_geometric', 'torch_geometric_temporal', 'pandas'}",
                        "def guard(name, *a, **kw):",
                        "    top = name.split('.')[0]",
                        "    if top in banned:",
                        "        raise ImportError('blocked offline dependency: ' + name)",
                        "    return real_import(name, *a, **kw)",
                        "builtins.__import__ = guard",
                        "from benchmark.evolvegcn_h_comparison.cli import main",
                        f"sys.exit(main({cli_args!r}))",
                    ]
                )
                env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
                proc = subprocess.run(
                    [sys.executable, "-c", script],
                    capture_output=True,
                    text=True,
                    env=env,
                    cwd=str(REPO_ROOT),
                )
                self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

            rec_doc = json.loads(rec_out.read_text(encoding="utf-8"))
            self.assertTrue(rec_doc["passed"])
            self.assertLessEqual(rec_doc["max_abs_diff"], 1e-12)
            shf_doc = json.loads(shf_out.read_text(encoding="utf-8"))
            expected_mean_mse = float(
                np.mean([item["validation_MSE"] for item in shf_doc["per_shuffle_seed"]])
            )
            self.assertAlmostEqual(
                shf_doc["validation_MSE_across_3_graphs"]["mean"], expected_mean_mse, places=12
            )

            # 拒绝覆盖已存在输出文件，以及拒绝将检查输出写到输入证据目录内部
            with self.assertRaises(checks.CheckError):
                checks.recompute_run(Path(rep["run_dir"]), output_path=rec_out)
            with self.assertRaises(checks.CheckError):
                checks.recompute_run(
                    Path(rep["run_dir"]),
                    output_path=Path(rep["run_dir"]) / "inside_input.json",
                )

    def test_select_tie_breaks_to_smaller_learning_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
            checkpoints.os, "fsync", lambda _fd: None
        ):
            tmp = Path(tmpdir)
            plan_path = write_plan_json(
                tmp / "plan.json",
                dataset="r0",
                graph_mode="no_edge",
                learning_rates=(0.001, 0.01),
            )
            keys = [(0, i) for i in range(6)]
            # 全零目标下，任何权重均输出/平局到相同 MSE=0，可构造精确平局
            zero_adapter = ev_data.from_arrays("r0", keys, np.zeros((6, 36), dtype=np.float64))
            # 通过写临时 parquet 走标准 run_fit
            import pandas as pd
            from benchmark.nograph_baseline import protocol as p01

            d_df = pd.DataFrame(
                [
                    {"r0_id": 0, "skill_id": i, **{m: 0.0 for m in p01.MONTHS}}
                    for i in range(6)
                ]
            )
            d_path = tmp / "zero_d.parquet"
            g_path = tmp / "zero_g.parquet"
            d_df.to_parquet(d_path, index=False)
            pd.DataFrame(columns=["r0_id", "row_id", "col_id"]).astype({"r0_id": "int64", "row_id": "int64", "col_id": "int64"}).to_parquet(g_path, index=False)

            r_big = runner.run_fit(
                {
                    "plan": str(plan_path),
                    "tier_id": "500",
                    "output_dir": str(tmp / "c_01"),
                    "seed": 0,
                    "lr": 0.01,
                    "demand_path": str(d_path),
                    "graph_path": str(g_path),
                    "require_published_shape": False,
                }
            )
            r_small = runner.run_fit(
                {
                    "plan": str(plan_path),
                    "tier_id": "500",
                    "output_dir": str(tmp / "c_001"),
                    "seed": 0,
                    "lr": 0.001,
                    "demand_path": str(d_path),
                    "graph_path": str(g_path),
                    "require_published_shape": False,
                }
            )
            # 将两候选 metrics.json 的最佳验证 MSE 设为精确平局，核验选模偏好较小学习率
            for c_dir in (Path(r_big["run_dir"]), Path(r_small["run_dir"])):
                m_path = c_dir / "metrics.json"
                m_doc = json.loads(m_path.read_text(encoding="utf-8"))
                m_doc["validation"]["best"]["MSE"] = 1.25
                m_path.write_text(json.dumps(m_doc, indent=2), encoding="utf-8")

            sel = selection.build_selection_payload([Path(r_big["run_dir"]), Path(r_small["run_dir"])])
            self.assertEqual(sel["selected_learning_rate"], 0.001)
            self.assertEqual(sel["winner_as_a"]["run_id"], "c_001")

    def test_formal_ledger_creation_and_cross_ledger_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pair = write_synthetic_parquet_pair(tmp / "data", dataset="r0", contexts=(0,), skills_per_ctx=8)
            plan_path = REPO_ROOT / "research" / "phases" / "P02" / "t008-r0-evolvegcn-h-v1-cuda.json"
            fake_formal_ledger = tmp / "reports" / "p02-t008-evolvegcn-h-execution-20261211-01" / "ledger.json"

            with mock.patch.object(resources, "T008_EVOLVEGCNH_LEDGER_PATH", fake_formal_ledger):
                # 首次正式 preflight 前正式账本未建 -> 直接 fit 必须拒绝
                with self.assertRaises(resources.ResourceError):
                    resources.require_formal_ledger(
                        fake_formal_ledger, resources.T008_EVOLVEGCNH_BATCH_ID, allow_create=False
                    )

                # 拒绝混用 T006 与 T008-LSTM 账本路径或批次 ID
                for bad_path, bad_id in (
                    (resources.FORBIDDEN_T006_LEDGER_PATH, resources.FORBIDDEN_T006_BATCH_ID),
                    (resources.FORBIDDEN_T008_LSTM_LEDGER_PATH, resources.FORBIDDEN_T008_LSTM_BATCH_ID),
                    (fake_formal_ledger, resources.FORBIDDEN_T006_BATCH_ID),
                    (fake_formal_ledger, resources.FORBIDDEN_T008_LSTM_BATCH_ID),
                ):
                    with self.assertRaises(resources.ResourceError):
                        resources.require_formal_ledger(bad_path, bad_id, allow_create=True)

                # 首次正式 preflight 创建独立 EvolveGCN-H 账本并生成 ledger_id
                with mock.patch.object(
                    resources,
                    "resource_availability",
                    return_value={
                        "status": "pass",
                        "failed": [],
                        "memory_available_bytes": protocol.AVAILABLE_MEMORY_MIN_BYTES + 1,
                        "disk_free_bytes": protocol.DISK_FREE_MIN_BYTES + 1,
                    },
                ):
                    pre = runner.run_preflight(
                        {
                            "plan": str(plan_path),
                            "tier_id": "500",
                            "purpose": "formal",
                            "ledger_path": str(fake_formal_ledger),
                            "batch_id": resources.T008_EVOLVEGCNH_BATCH_ID,
                            "demand_path": str(pair["demand_path"]),
                            "graph_path": str(pair["graph_path"]),
                            "require_published_shape": False,
                        }
                    )
                self.assertTrue(fake_formal_ledger.is_file())
                ledger_doc = json.loads(fake_formal_ledger.read_text(encoding="utf-8"))
                self.assertEqual(ledger_doc["batch_id"], resources.T008_EVOLVEGCNH_BATCH_ID)
                self.assertTrue(ledger_doc.get("ledger_id"))
                self.assertEqual(pre["ledger"]["ledger_id"], ledger_doc["ledger_id"])

                # budget-debit 幂等验证
                deb1 = runner.run_budget_debit(
                    {
                        "purpose": "formal",
                        "ledger_path": str(fake_formal_ledger),
                        "batch_id": resources.T008_EVOLVEGCNH_BATCH_ID,
                        "debit_id": "test-debit-01",
                        "seconds": 120.0,
                        "note": "smoke debit",
                    }
                )
                self.assertEqual(deb1["ledger"]["debited_seconds"], 120.0)
                deb2 = runner.run_budget_debit(
                    {
                        "purpose": "formal",
                        "ledger_path": str(fake_formal_ledger),
                        "batch_id": resources.T008_EVOLVEGCNH_BATCH_ID,
                        "debit_id": "test-debit-01",
                        "seconds": 120.0,
                        "note": "smoke debit",
                    }
                )
                self.assertEqual(deb2["ledger"]["debited_seconds"], 120.0)

    def test_control_trigger_thresholds_and_learning_ready_gate(self) -> None:
        def _fake_a_runs(val_mses, last_mse: float):
            return {
                seed: {
                    "state": "completed",
                    "validation_metrics": {"best": {"MSE": float(val_mses[seed])}},
                    "baselines": {"scores": {"LastValue": {"MSE": float(last_mse)}}},
                }
                for seed in (0, 1, 2)
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            gru_json = tmp / "gru_ref.json"
            gru_json.write_text(json.dumps({"validation_MSE": 100.0}), encoding="utf-8")

            # 1. learning_ready=True 且 3-seed 均值相对 min(GRU=100, LastValue=120) 差距 +4% (<=5%) -> triggered=True
            res_mean = diagnostics.evaluate_control_trigger(
                _fake_a_runs([100.0, 104.0, 108.0], 120.0),
                gru_reference=str(gru_json),
                learning_ready=True,
            )
            self.assertEqual(res_mean["best_reference_model"], "GRU")
            self.assertTrue(res_mean["gap_within_threshold"])
            self.assertTrue(res_mean["triggered"])
            self.assertFalse(res_mean["test_labels_used"])

            # 2. learning_ready=True 且 均值=+10% 超限，但中位数=+3% <= 5% -> triggered=True
            res_median = diagnostics.evaluate_control_trigger(
                _fake_a_runs([100.0, 103.0, 127.0], 120.0),
                gru_reference=100.0,
                learning_ready=True,
            )
            self.assertGreater(res_median["relative_gap_mean"], 0.05)
            self.assertLessEqual(res_median["relative_gap_median"], 0.05)
            self.assertTrue(res_median["triggered"])

            # 3. learning_ready=False 即使差距为 0% -> triggered=False
            res_unready = diagnostics.evaluate_control_trigger(
                _fake_a_runs([100.0, 100.0, 100.0], 120.0),
                gru_reference=100.0,
                learning_ready=False,
            )
            self.assertTrue(res_unready["gap_within_threshold"])
            self.assertFalse(res_unready["triggered"])

            # 4. learning_ready=True 但均值与中位数均 > 5% (+8%) -> triggered=False
            res_miss = diagnostics.evaluate_control_trigger(
                _fake_a_runs([108.0, 108.0, 108.0], 100.0),
                gru_reference=120.0,
                learning_ready=True,
            )
            self.assertEqual(res_miss["best_reference_model"], "LastValue")
            self.assertFalse(res_miss["gap_within_threshold"])
            self.assertFalse(res_miss["triggered"])
