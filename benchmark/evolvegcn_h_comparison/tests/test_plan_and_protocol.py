"""协议绑定、研究初始计划解析、越界拒绝与开发命名空间保护测试。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from benchmark.evolvegcn_h_comparison import artifacts, plan as ev_plan, protocol

from benchmark.evolvegcn_h_comparison.tests.fixtures import REPO_ROOT, write_plan_json


class PlanAndProtocolTests(unittest.TestCase):
    def test_research_initial_plans_resolve_and_bind(self) -> None:
        for dataset in ("r0", "region", "r1"):
            plan_path = REPO_ROOT / "research" / "phases" / "P02" / f"t008-{dataset}-evolvegcn-h-v1-cuda.json"
            resolved = ev_plan.ExperimentPlan.load(plan_path)
            self.assertEqual(resolved.dataset, dataset)
            self.assertEqual(resolved.mode, "count")
            self.assertEqual(resolved.model, "EvolveGCNH")
            self.assertEqual(resolved.graph_mode, "real")
            self.assertEqual(resolved.learning_rates, (0.001, 0.003, 0.01))
            self.assertEqual(resolved.protocol_documents, (protocol.P02_T008_EVOLVEGCNH_PROTOCOL_REL,))
            tier = resolved.tier("500")
            self.assertEqual(tier.epochs, 500)
            self.assertEqual(tier.diagnostic_epochs, (10, 50, 100, 200, 300, 400, 500))
            self.assertEqual(tier.tail_start_epoch, 400)
            self.assertEqual(tier.tail_end_epoch, 500)
            ev_plan.require_formal_plan(resolved)
            # plan_sha256 稳定性校验
            self.assertEqual(resolved.sha256, ev_plan.ExperimentPlan.load(plan_path).sha256)

    def test_out_of_scope_plans_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bad_cases = [
                {"dataset": "r2"},
                {"mode": "rate"},
                {"model": "GRU"},
                {"graph_mode": "complete"},
                {"learning_rates": [1e-4, 1e-3]},
                {"learning_rates": [1e-3]},  # real 筛选模式至少需 2 个学习率
                {"learning_rates": [1e-3, 1e-3]},
                {
                    "tiers": [
                        {
                            "id": "400",
                            "epochs": 400,
                            "diagnostic_epochs": [10, 320, 400],
                            "tail_start_epoch": 320,
                            "tail_end_epoch": 400,
                        }
                    ]
                },
                {
                    "tiers": [
                        {
                            "id": "1300",
                            "epochs": 1300,
                            "diagnostic_epochs": [10, 1000, 1300],
                            "tail_start_epoch": 1000,
                            "tail_end_epoch": 1300,
                        }
                    ]
                },
                {
                    "tiers": [
                        {
                            "id": "500",
                            "epochs": 500,
                            "diagnostic_epochs": [50, 400, 500],  # 缺少 10
                            "tail_start_epoch": 400,
                            "tail_end_epoch": 500,
                        }
                    ]
                },
                {
                    "tiers": [
                        {
                            "id": "500",
                            "epochs": 500,
                            "diagnostic_epochs": [10, 300, 500],  # 缺少 tail_start_epoch 400
                            "tail_start_epoch": 400,
                            "tail_end_epoch": 500,
                        }
                    ]
                },
                {
                    "tiers": [
                        {
                            "id": "500",
                            "epochs": 500,
                            "diagnostic_epochs": [10, 410, 500],
                            "tail_start_epoch": 410,  # > floor(0.8 * 500) = 400
                            "tail_end_epoch": 500,
                        }
                    ]
                },
                {"unknown_extra_field": True},
            ]
            for idx, override in enumerate(bad_cases):
                base = {
                    "schema_version": 1,
                    "scientific_version": protocol.SCIENTIFIC_VERSION,
                    "dataset": "r0",
                    "mode": "count",
                    "model": "EvolveGCNH",
                    "graph_mode": "real",
                    "learning_rates": [0.001, 0.01],
                    "tiers": [
                        {
                            "id": "500",
                            "epochs": 500,
                            "diagnostic_epochs": [10, 400, 500],
                            "tail_start_epoch": 400,
                            "tail_end_epoch": 500,
                        }
                    ],
                }
                base.update(override)
                p = tmp / f"bad_{idx}.json"
                p.write_text(json.dumps(base), encoding="utf-8")
                with self.assertRaises((ev_plan.PlanError, protocol.ProtocolError)):
                    ev_plan.ExperimentPlan.load(p)

    def test_tampered_binding_rejected_before_directory_reservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            plan_path = write_plan_json(tmp / "real.json")
            resolved = ev_plan.ExperimentPlan.load(plan_path)
            tampered_binding = json.loads(
                protocol.P02_T008_EVOLVEGCNH_BINDING_PATH.read_text(encoding="utf-8")
            )
            tampered_binding["allowed_plan"]["maximum_target_epoch"] = 999
            bad_bind_path = tmp / "bad.binding.json"
            bad_bind_path.write_text(json.dumps(tampered_binding), encoding="utf-8")
            with mock.patch.object(protocol, "P02_T008_EVOLVEGCNH_BINDING_PATH", bad_bind_path):
                with self.assertRaises(protocol.ProtocolError):
                    ev_plan.require_formal_plan(resolved)

    def test_development_namespace_protection_blocks_protected_roots_and_aliases(self) -> None:
        protected_targets = [
            REPO_ROOT / "research" / "runs" / "dev_leak",
            REPO_ROOT / "research" / "dev_leak",
            REPO_ROOT / "experiments_archive" / "dev_leak",
            REPO_ROOT / "dataset" / "dev_leak",
            REPO_ROOT / "benchmark" / "dev_leak",
        ]
        for target in protected_targets:
            with self.assertRaises(artifacts.ArtifactError):
                artifacts.check_development_namespace("development", target, repo=REPO_ROOT)

        # 通过符号链接/realpath 别名指向 research/runs 同样被阻止
        fake_alias = REPO_ROOT / "scratch" / "alias_to_formal"
        protected_resolved = str((REPO_ROOT / "research" / "runs" / "sneaky").resolve())
        with mock.patch.object(artifacts.os.path, "realpath", side_effect=lambda p: protected_resolved if "alias_to_formal" in str(p) else os.path.abspath(str(p))):
            with self.assertRaises(artifacts.ArtifactError):
                artifacts.check_development_namespace("development", fake_alias, repo=REPO_ROOT)

        # scratch/evolvegcn-h-comparison 合法放行
        ok_path = REPO_ROOT / "scratch" / "evolvegcn-h-comparison" / "unit_ok"
        self.assertTrue(
            str(artifacts.check_development_namespace("development", ok_path, repo=REPO_ROOT)).endswith("unit_ok")
        )
