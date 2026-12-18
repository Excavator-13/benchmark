"""测试任务 3.1, 3.2, 4.1, 4.2, 4.3 & 5.1：账本/预检/成本门/锁定/P01对齐/报告/端到端/脱机复算。"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from benchmark.nograph_baseline import protocol as p01
from benchmark.temporal_backtest import baselines, checks, cli, engine, ledger, matrix, protocol, runner
from benchmark.temporal_backtest import data as t013_data
from benchmark.temporal_backtest.tests import fixtures


class GatesBaselinesReportRecomputeTests(unittest.TestCase):
    def test_ledger_isolation_worker_lock_preflight_and_cost_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            demand_path = fixtures.write_synthetic_r0_parquet(tmp_path / "r0.parquet", num_nodes=10)
            out_dir = tmp_path / "out"
            cfg_path = fixtures.write_fixture_config(
                tmp_path / "config.json",
                output_root=out_dir,
                demand_path=demand_path,
                epochs_recurrent=8,
                epochs_evolvegcn=8,
                sample_epochs=5,
            )
            cfg = protocol.BacktestConfig.load(cfg_path)

            for forbidden in protocol.FORBIDDEN_HISTORICAL_LEDGERS:
                with self.assertRaises(protocol.T013Error):
                    ledger.SessionLedger.load_or_create(cfg, explicit_path=forbidden)

            bad_ledger = tmp_path / "t008_ledger.json"
            bad_ledger.write_text(
                json.dumps({"batch_id": "p02-t008-lstm-v6-20261210-01", "entries": []}),
                encoding="utf-8",
            )
            with self.assertRaises(protocol.T013Error):
                ledger.SessionLedger.load_or_create(cfg, explicit_path=bad_ledger)

            lock_path = ledger.worker_lock_path(cfg.ledger_path)
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path.write_text(json.dumps({"pid": os.getpid(), "owner": "active"}), encoding="utf-8")
            with self.assertRaises(protocol.T013Paused):
                runner.run_preflight(cfg)
            lock_path.unlink()

            with self.assertRaises(protocol.T013Blocked):
                runner.run_preflight(cfg, memory_available_bytes=128)
            pre_fail = json.loads((out_dir / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(pre_fail["status"], "fail")

            with self.assertRaises(protocol.T013Blocked):
                runner.run_preflight(cfg, missing_dependencies=["pyarrow"])

            pre_ok = runner.run_preflight(cfg)
            self.assertEqual(pre_ok["status"], "pass")
            self.assertEqual(pre_ok["compute_probe"]["status"], "pass")
            self.assertTrue(pre_ok["compute_probe"]["checks"]["stable_topk_order"])
            self.assertTrue(pre_ok["compute_probe"]["checks"]["identity_convolution"])

            tight_cfg_path = fixtures.write_fixture_config(
                tmp_path / "tight_config.json",
                output_root=out_dir,
                demand_path=demand_path,
                epochs_recurrent=8,
                epochs_evolvegcn=8,
                sample_epochs=5,
                limits={"spend_seconds": 0.0001},
            )
            tight_cfg = protocol.BacktestConfig.load(tight_cfg_path)
            with self.assertRaises(protocol.T013Blocked):
                runner.run_cost_sample(tight_cfg)
            cost_doc = json.loads((out_dir / "cost-sample.json").read_text(encoding="utf-8"))
            self.assertEqual(cost_doc["status"], "fail")
            self.assertAlmostEqual(cost_doc["report_reserve_fraction"], 0.30)

    def test_real_r0_p01_t007_baseline_alignment_and_mismatch_rejection(self) -> None:
        r0_path = p01.demand_path("r0")
        self.assertTrue(r0_path.is_file(), "dataset/demand/r0.parquet must exist")

        observed_reads: list[tuple[str, ...]] = []
        orig_read_parquet = pd.read_parquet

        def spy_read_parquet(path: Path, *args, **kwargs):
            cols = tuple(kwargs.get("columns") or ())
            observed_reads.append(cols)
            return orig_read_parquet(path, *args, **kwargs)

        t013_data.EVAL_ACCESS.reset()
        with mock.patch.object(pd, "read_parquet", side_effect=spy_read_parquet):
            t013_data.EVAL_ACCESS.arm("report", "p01-t007-verify-lock")
            try:
                bundle_a = t013_data.load_fold_eval_bundle("A", demand_path=r0_path, stage="report")
                bundle_b = t013_data.load_fold_eval_bundle("B", demand_path=r0_path, stage="report")
            finally:
                t013_data.EVAL_ACCESS.disarm()

        for cols in observed_reads:
            self.assertFalse(set(cols) & set(t013_data.NEVER_DECODED_MONTHS))

        res_a = baselines.compute_fold_eval_baselines(bundle_a, verify_p01_reference=True)
        res_b = baselines.compute_fold_eval_baselines(bundle_b, verify_p01_reference=True)

        self.assertEqual(res_a["p01_t007_alignment"]["status"], "pass")
        self.assertEqual(res_b["p01_t007_alignment"]["status"], "pass")
        self.assertAlmostEqual(res_a["shared_ridge_selected_lambda"], 0.1)
        self.assertAlmostEqual(res_b["shared_ridge_selected_lambda"], 1.0)
        self.assertEqual(res_a["p01_t007_naive_ref"], "LastValue")
        self.assertEqual(res_b["p01_t007_naive_ref"], "TrainMean21")

        tampered = dict(res_a)
        tampered["identity"] = {**res_a["identity"], "source_sha256": "0" * 64}
        with self.assertRaises(protocol.T013Error):
            baselines.verify_p01_t007_alignment("A", tampered)

        tampered_metric = dict(res_b)
        tampered_metric["shared_ridge_selected_lambda"] = 0.01
        with self.assertRaises(protocol.T013Error):
            baselines.verify_p01_t007_alignment("B", tampered_metric)

    def test_end_to_end_44_trajectories_nonblocking_lock_report_and_offline_recompute(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            demand_path = fixtures.write_synthetic_r0_parquet(
                tmp_path / "synth_r0.parquet", num_nodes=8, seed=42
            )
            out_dir = tmp_path / "delivery"
            cfg_path = fixtures.write_fixture_config(
                tmp_path / "config.json",
                output_root=out_dir,
                demand_path=demand_path,
                epochs_recurrent=6,
                epochs_evolvegcn=6,
                sample_epochs=5,
                node_chunk=4,
            )
            cfg = protocol.BacktestConfig.load(cfg_path)
            t013_data.EVAL_ACCESS.reset()

            # 令非阻断学习诊断不达标，检验 lock/report 照常放行且记录 learning_ready=False
            with mock.patch.object(protocol, "LEARNING_TRAIN_REDUCTION", 0.999999), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["preflight", "--config", str(cfg_path)]), 0)
                self.assertEqual(cli.main(["cost-sample", "--config", str(cfg_path)]), 0)

                # 未锁前 report 必须被阻断且未生成报告
                self.assertEqual(cli.main(["report", "--config", str(cfg_path)]), 4)
                self.assertFalse((out_dir / "report" / "report.json").exists())

                # 未 select 前禁止拟合 confirmation/repeat
                self.assertEqual(
                    cli.main(["fit", "--config", str(cfg_path), "--trajectory", "A-GRU-s1-a"]), 4
                )

                # 故意在第 3 轮中断一条筛选轨迹并通过 CLI resume 续跑
                specs = matrix.resolve_matrix(cfg)
                bundle_a = t013_data.load_fold_fit_bundle("A", demand_path=demand_path, stage="fit")
                interrupted_spec = matrix.spec_by_id(specs, "A-GRU-s0-lr3e-3-screen")
                t_dir = runner.trajectory_dir(out_dir, interrupted_spec.trajectory_id)
                partial_runner = engine.TrajectoryRunner(
                    bundle_a,
                    cfg,
                    interrupted_spec,
                    learning_rate=float(interrupted_spec.learning_rate),
                    on_epoch_complete=lambda tr: runner._save_epoch_snapshot(t_dir, tr),
                )
                partial_runner.run(max_epoch=3)
                self.assertTrue((t_dir / "recovery" / "last.pt").is_file())
                self.assertEqual(
                    cli.main(
                        ["resume", "--config", str(cfg_path), "--trajectory", interrupted_spec.trajectory_id]
                    ),
                    0,
                )

                # 完成全部 14 条 screening 与 6 块 select
                self.assertEqual(cli.main(["fit", "--config", str(cfg_path), "--all-screening"]), 0)
                self.assertEqual(cli.main(["select", "--config", str(cfg_path), "--block", "A:GRU"]), 0)
                self.assertEqual(cli.main(["lock", "--config", str(cfg_path)]), 4)

                self.assertEqual(cli.main(["select", "--config", str(cfg_path)]), 0)
                self.assertTrue((out_dir / "selection.json").is_file())
                # 缺 remaining 30 条拟合时 lock 阻断
                self.assertEqual(cli.main(["lock", "--config", str(cfg_path)]), 4)

                # 跑完其余 30 条，达成 44 条完整拟合
                self.assertEqual(cli.main(["fit", "--config", str(cfg_path), "--all-pending"]), 0)
                self.assertEqual(len(list((out_dir / "trajectories").iterdir())), 44)

                # 破坏重复对校验（在副本中改 b 预测超出 1e-6 容差），核验 lock 阻断
                broken_dir = tmp_path / "broken_copy"
                shutil.copytree(out_dir, broken_dir)
                broken_cfg_path = fixtures.write_fixture_config(
                    tmp_path / "broken_cfg.json",
                    output_root=broken_dir,
                    demand_path=demand_path,
                    epochs_recurrent=6,
                    epochs_evolvegcn=6,
                    sample_epochs=5,
                )
                b_arr_path = broken_dir / "trajectories" / "B-LSTM-s1-b" / "arrays.npz"
                with np.load(b_arr_path, allow_pickle=False) as loaded:
                    b_pred = np.array(loaded["validation_prediction"]) + 10.0
                    b_gold = np.array(loaded["validation_targets"])
                    b_keys = np.array(loaded["node_keys"])
                np.savez(
                    b_arr_path,
                    validation_prediction=b_pred,
                    validation_targets=b_gold,
                    node_keys=b_keys,
                )
                b_met_path = broken_dir / "trajectories" / "B-LSTM-s1-b" / "metrics.json"
                b_met = json.loads(b_met_path.read_text(encoding="utf-8"))
                b_met["best"]["validation_prediction_sha256"] = engine.array_sha256(b_pred)
                b_met["validation"]["best"]["MSE"] = float(np.mean((b_pred - b_gold) ** 2))
                b_met["validation"]["best"]["MAE"] = float(np.mean(np.abs(b_pred - b_gold)))
                b_met_path.write_text(json.dumps(b_met), encoding="utf-8")
                self.assertEqual(cli.main(["lock", "--config", str(broken_cfg_path)]), 4)
                self.assertFalse((broken_dir / "lock.json").exists())

                # 正常目录 lock 成功（即使 learning_ready=False）
                self.assertEqual(cli.main(["lock", "--config", str(cfg_path)]), 0)
                lock_doc = json.loads((out_dir / "lock.json").read_text(encoding="utf-8"))
                self.assertTrue(lock_doc["eval_unlocked"])
                self.assertEqual(lock_doc["block_count"], 6)
                self.assertEqual(lock_doc["total_trajectories"], 44)
                self.assertEqual(lock_doc["validation_repetition_gate"]["passed_pairs"], 18)
                self.assertFalse(lock_doc["learning_diagnostics"]["blocking"])
                self.assertFalse(lock_doc["learning_diagnostics"]["all_blocks_learning_ready"])

                # 篡改 lock.json 或锁定轨迹 best.pt 后，report 必须阻断且不生成 report.json
                tamper_lock_dir = tmp_path / "tamper_lock_for_report"
                shutil.copytree(out_dir, tamper_lock_dir)
                tamper_lock_cfg = fixtures.write_fixture_config(
                    tmp_path / "tamper_lock_cfg.json",
                    output_root=tamper_lock_dir,
                    demand_path=demand_path,
                    epochs_recurrent=6,
                    epochs_evolvegcn=6,
                    sample_epochs=5,
                )
                tl_path = tamper_lock_dir / "lock.json"
                tl_doc = json.loads(tl_path.read_text(encoding="utf-8"))
                tl_doc["total_trajectories"] = 43
                tl_path.write_text(json.dumps(tl_doc), encoding="utf-8")
                self.assertEqual(cli.main(["report", "--config", str(tamper_lock_cfg)]), 4)
                self.assertFalse((tamper_lock_dir / "report" / "report.json").exists())

                tamper_wt_dir = tmp_path / "tamper_weights_for_report"
                shutil.copytree(out_dir, tamper_wt_dir)
                tamper_wt_cfg = fixtures.write_fixture_config(
                    tmp_path / "tamper_wt_cfg.json",
                    output_root=tamper_wt_dir,
                    demand_path=demand_path,
                    epochs_recurrent=6,
                    epochs_evolvegcn=6,
                    sample_epochs=5,
                )
                wt_path = tamper_wt_dir / "trajectories" / "A-GRU-s1-a" / "weights" / "best.pt"
                wt_path.write_bytes(wt_path.read_bytes() + b"\x00")
                self.assertEqual(cli.main(["report", "--config", str(tamper_wt_cfg)]), 4)
                self.assertFalse((tamper_wt_dir / "report" / "report.json").exists())

                # 正常解锁 report
                self.assertEqual(cli.main(["report", "--config", str(cfg_path)]), 0)

            rep_doc = json.loads((out_dir / "report" / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_doc["evidence_role"], "development_backtest")
            self.assertEqual(rep_doc["eval_split_name"], "eval")
            self.assertFalse(rep_doc["main_test_months_2023_07_to_12_decoded"])
            self.assertEqual(checks._assert_no_test_split_keys(rep_doc), [])
            self.assertEqual(rep_doc["repetition_checks"]["validation"]["passed_pairs"], 18)
            self.assertEqual(rep_doc["repetition_checks"]["eval"]["passed_pairs"], 18)
            self.assertEqual(len(rep_doc["trajectories"]), 36)
            self.assertEqual(len(rep_doc["cross_seed_summaries"]), 6)
            for block in matrix.all_blocks():
                cs = rep_doc["cross_seed_summaries"][block.block_id]
                self.assertEqual(len(cs["per_seed"]), 3)
                for stat_key in ("mean", "median", "std", "min", "max", "range"):
                    self.assertIsNotNone(cs["eval"]["MAE"][stat_key])
                self.assertIn("worst_seed_eval", cs)
                self.assertIn(block.block_id, rep_doc["rank_shifts"]["within_model_seeds"])
            for model_name in protocol.MODELS:
                self.assertIn(model_name, rep_doc["cross_period_judgments"])

            for event in t013_data.EVAL_ACCESS.decode_log:
                if event.get("event") == "decode":
                    self.assertFalse(set(event["columns"]) & set(t013_data.NEVER_DECODED_MONTHS))

            # 移走/删除源 parquet，通过独立子进程拦截 torch/pandas/pyarrow 验证纯 NumPy 脱机 CLI recompute
            demand_path.unlink()
            self.assertFalse(demand_path.exists())
            rec_out = tmp_path / "recompute_result.json"
            probe_script = "\n".join(
                [
                    "import sys",
                    "class Blocker:",
                    "    def find_spec(self, fullname, path=None, target=None):",
                    "        if fullname.split('.', 1)[0] in {'torch', 'pandas', 'pyarrow'}:",
                    "            raise ImportError(f'blocked {fullname}')",
                    "        return None",
                    "sys.meta_path.insert(0, Blocker())",
                    "from benchmark.temporal_backtest import cli",
                    f"raise SystemExit(cli.main(['recompute', '--delivery-dir', {str(out_dir)!r}, '--output', {str(rec_out)!r}]))",
                ]
            )
            proc = subprocess.run(
                [sys.executable, "-c", probe_script],
                cwd=str(p01.REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            rec = json.loads(rec_out.read_text(encoding="utf-8"))
            self.assertTrue(rec["passed"])
            self.assertTrue(rec["saved_only"])
            self.assertFalse(rec["source_parquet_touched"])
            self.assertFalse(rec["model_refit"])
            self.assertLessEqual(rec["max_abs_diff"], 1e-12)

            # 缺件/篡改交付目录拒绝测试
            tamper_dir_1 = tmp_path / "tamper_missing_arr"
            shutil.copytree(out_dir, tamper_dir_1)
            (tamper_dir_1 / "report" / "arrays.npz").unlink()
            self.assertFalse(checks.recompute_delivery(tamper_dir_1)["passed"])

            tamper_dir_2 = tmp_path / "tamper_report_val"
            shutil.copytree(out_dir, tamper_dir_2)
            t_rep_path = tamper_dir_2 / "report" / "report.json"
            t_rep = json.loads(t_rep_path.read_text(encoding="utf-8"))
            t_rep["cross_seed_summaries"]["A:GRU"]["eval"]["MAE"]["mean"] += 99.0
            t_rep_path.write_text(json.dumps(t_rep), encoding="utf-8")
            self.assertFalse(checks.recompute_delivery(tamper_dir_2)["passed"])

            tamper_dir_3 = tmp_path / "tamper_traj_history"
            shutil.copytree(out_dir, tamper_dir_3)
            h_path = tamper_dir_3 / "trajectories" / "A-GRU-s1-a" / "history.json"
            h_path.write_text(h_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            self.assertFalse(checks.recompute_delivery(tamper_dir_3)["passed"])
