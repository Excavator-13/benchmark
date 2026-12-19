"""测试任务 1.1 & 1.2：协议绑定、44 条矩阵、目录隔离、主切分拒止与列读取哨兵。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch

from benchmark.nograph_baseline import protocol as p01
from benchmark.temporal_backtest import matrix, protocol, runner
from benchmark.temporal_backtest import data as t013_data
from benchmark.temporal_backtest.tests import fixtures


class ProtocolMatrixDataTests(unittest.TestCase):
    def test_protocol_binding_and_44_matrix_enumeration(self) -> None:
        proto_id = protocol.protocol_identity_payload()
        self.assertEqual(proto_id["scientific_version"], "P2-t013-r0-backtest-L6-H3-v1")
        self.assertEqual(
            proto_id["documents"][0]["path"],
            "research/phases/P02/t013-backtest-protocol.md",
        )
        self.assertEqual(len(proto_id["documents"][0]["sha256"]), 64)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            demand_path = fixtures.write_synthetic_r0_parquet(tmp_path / "r0.parquet")
            cfg_path = fixtures.write_fixture_config(
                tmp_path / "config.json",
                output_root=tmp_path / "out",
                demand_path=demand_path,
            )
            cfg = protocol.BacktestConfig.load(cfg_path)
            plan = matrix.plan_payload(cfg)
            specs = matrix.resolve_matrix(cfg)

            self.assertEqual(len(specs), 44)
            self.assertEqual(plan["block_count"], 6)
            self.assertEqual(plan["trajectory_count"], 44)
            self.assertEqual(plan["screening_count"], 14)
            self.assertEqual(plan["confirmation_a_count"], 12)
            self.assertEqual(plan["repeat_b_count"], 18)
            self.assertEqual(plan["sampled_count"], 6)

            by_model = {m: [s for s in specs if s.model == m] for m in protocol.MODELS}
            self.assertEqual(len(by_model["GRU"]), 14)
            self.assertEqual(len(by_model["LSTM"]), 14)
            self.assertEqual(len(by_model["EvolveGCNH"]), 16)
            for fold in protocol.FOLDS:
                self.assertEqual(len([s for s in specs if s.fold == fold]), 22)

            fake_selections = {}
            for block in matrix.all_blocks():
                screen = matrix.block_screening_specs(specs, block.fold, block.model)
                winner = screen[1] if len(screen) > 1 else screen[0]
                fake_selections[block.block_id] = {
                    "winner_trajectory_id": winner.trajectory_id,
                    "selected_learning_rate": winner.learning_rate,
                }
            pairs = matrix.resolved_a_and_b_pairs(fake_selections)
            self.assertEqual(len(pairs), 18)
            s0_pairs = [p for p in pairs if p["model_seed"] == 0]
            self.assertEqual(len(s0_pairs), 6)
            self.assertTrue(all(p["seed0_winner_reused_as_a"] for p in s0_pairs))
            self.assertTrue(all(p["trajectory_a"].endswith("-screen") for p in s0_pairs))

    def test_formal_fixture_isolation_and_main_split_rejection(self) -> None:
        repo = p01.REPO_ROOT
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for bad_root in (
                repo / "research" / "runs" / "bad-fixture",
                repo / "research" / "bad-fixture",
                repo / "dataset" / "bad-fixture",
                repo / "benchmark" / "bad-fixture",
            ):
                with self.assertRaises(protocol.T013Error):
                    protocol.validate_output_root(bad_root, "fixture", repo=repo)

            with self.assertRaises(protocol.T013Error):
                protocol.validate_output_root(tmp_path / "formal-outside", "formal", repo=repo)
            resolved_formal = protocol.validate_output_root(
                repo / "research" / "runs" / "p02-t013-unit-check", "formal", repo=repo
            )
            self.assertTrue(str(resolved_formal).endswith("p02-t013-unit-check"))

            for main_ver in (
                "P2-effective-training-L6-H3-v3",
                "P2-effective-training-L6-H3-v6-t008-lstm",
                "P2-t008-evolvegcn-h-L6-H3-v1",
                "P2-EvolveGCNH-ablation-L6-H3-v2",
            ):
                with self.assertRaises(protocol.T013Error):
                    protocol.reject_main_split_artifact({"scientific_version": main_ver}, label="test")

            with self.assertRaises(protocol.T013Error):
                protocol.reject_main_split_artifact({"train_starts": list(range(19))}, label="19-win")
            with self.assertRaises(protocol.T013Error):
                protocol.reject_main_split_artifact({"test_starts": [24, 25, 26, 27]}, label="test-grid")

            demand_path = fixtures.write_synthetic_r0_parquet(tmp_path / "r0.parquet")
            cfg_path = fixtures.write_fixture_config(
                tmp_path / "config.json",
                output_root=tmp_path / "out",
                demand_path=demand_path,
            )
            cfg = protocol.BacktestConfig.load(cfg_path)
            fake_t006_ckpt = tmp_path / "p02-t006-r0-gru-last.pt"
            torch.save(
                {"scientific_version": "P2-effective-training-L6-H3-v3", "completed_epoch": 10},
                fake_t006_ckpt,
            )
            with self.assertRaises(protocol.T013Error):
                runner.run_fit(cfg, trajectory_id="A-GRU-s0-lr1e-3-screen", resume_from=fake_t006_ckpt)

            fake_payload_ckpt = tmp_path / "disguised.pt"
            torch.save(
                {"scientific_version": "P2-EvolveGCNH-ablation-L6-H3-v2", "completed_epoch": 10},
                fake_payload_ckpt,
            )
            runner.run_preflight(cfg)
            runner.run_cost_sample(cfg)
            with self.assertRaises(protocol.T013Error):
                runner.run_resume(
                    cfg, trajectory_id="A-GRU-s0-lr1e-3-screen", resume_from=fake_payload_ckpt
                )

    def test_fold_rms_masks_and_column_projection_isolation_sentinels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1) 毒化 month 21..35 (含 Fold A eval 2022-10..12 与主测试期)：验证 Fold A fit 完全不触及
            poisoned_fold_a = fixtures.write_synthetic_r0_parquet(
                tmp_path / "poisoned_a.parquet", num_nodes=12, poison_from_month_index=21
            )
            bundle_a_only = t013_data.load_fold_fit_bundle("A", demand_path=poisoned_fold_a, stage="fit")
            self.assertEqual(bundle_a_only.decoded_months, p01.MONTHS[:21])

            # 2) 毒化 month 24..35 (含 Fold B eval 2023-01..03 与主测试期 2023-07..12)：
            #    验证 preflight / cost-sample / fit / select 全流程两折均不触及
            poisoned_path = fixtures.write_synthetic_r0_parquet(
                tmp_path / "poisoned_r0.parquet", num_nodes=12, poison_from_month_index=24
            )
            cfg_path = fixtures.write_fixture_config(
                tmp_path / "config.json",
                output_root=tmp_path / "out",
                demand_path=poisoned_path,
                epochs_recurrent=6,
                epochs_evolvegcn=6,
                sample_epochs=5,
            )
            cfg = protocol.BacktestConfig.load(cfg_path)

            observed_reads: list[tuple[str, ...]] = []
            orig_read_parquet = pd.read_parquet

            def spy_read_parquet(path: Path, *args, **kwargs):
                cols = tuple(kwargs.get("columns") or ())
                observed_reads.append(cols)
                return orig_read_parquet(path, *args, **kwargs)

            t013_data.EVAL_ACCESS.reset()
            with mock.patch.object(pd, "read_parquet", side_effect=spy_read_parquet):
                runner.run_preflight(cfg)
                runner.run_cost_sample(cfg)
                runner.run_fit(cfg, trajectory_id="A-GRU-s0-lr1e-3-screen")
                runner.run_fit(cfg, trajectory_id="A-GRU-s0-lr3e-3-screen")
                runner.run_select(cfg, block="A:GRU")

            self.assertGreater(len(observed_reads), 0)
            for cols in observed_reads:
                self.assertFalse(set(cols) & set(t013_data.NEVER_DECODED_MONTHS))
                if "2022-10" not in cols:
                    self.assertLessEqual(set(cols), set(("r0_id", "skill_id") + p01.MONTHS[:21]))
                else:
                    self.assertFalse(set(cols) & set(p01.FOLD_B.eval_target_months))

            bundle_a = t013_data.load_fold_fit_bundle("A", demand_path=poisoned_path, stage="test")
            bundle_b = t013_data.load_fold_fit_bundle("B", demand_path=poisoned_path, stage="test")
            self.assertEqual(bundle_a.rms_info["fitting_month_count"], 18)
            self.assertEqual(bundle_b.rms_info["fitting_month_count"], 21)
            self.assertNotEqual(bundle_a.scale, bundle_b.scale)
            self.assertIn("activity_fit18_inactive", bundle_a.masks)
            self.assertIn("constant_fit18", bundle_a.masks)
            self.assertIn("activity_fit21_inactive", bundle_b.masks)
            self.assertIn("constant_fit21", bundle_b.masks)

            t013_data.EVAL_ACCESS.disarm()
            with self.assertRaises(t013_data.EvalAccessError):
                t013_data.load_fold_eval_bundle("A", demand_path=poisoned_path, stage="sneaky-fit")
            with self.assertRaises(t013_data.EvalAccessError):
                t013_data.load_fold_eval_bundle("B", demand_path=poisoned_path, stage="sneaky-fit")
            self.assertGreaterEqual(len(t013_data.EVAL_ACCESS.blocked_attempts), 2)

            t013_data.EVAL_ACCESS.arm("report", "dummy-lock-sha")
            try:
                with self.assertRaises(t013_data.EvalAccessError):
                    t013_data.EVAL_ACCESS.require("report", "B", list(t013_data.MAIN_TEST_MONTHS))
            finally:
                t013_data.EVAL_ACCESS.disarm()
