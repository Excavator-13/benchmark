"""Staged configuration: validation, propagation and evidence identity."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
import uuid
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

import temporal_fixtures as fx
import temporal_plan_fixtures as pfx
from benchmark.multivariate_time_series.temporal import (
    cli,
    checkpoints,
    data as temporal_data,
    diagnostics,
    engine,
    plan as temporal_plan,
    protocol,
    recovery,
    resources,
    runner,
    selection as temporal_selection,
)


class PlanValidationTests(unittest.TestCase):
    def test_rejects_missing_required_fields(self):
        for field in pfx.plan_payload():
            with self.subTest(field=field):
                payload = pfx.plan_payload()
                payload.pop(field)
                with self.assertRaises(temporal_plan.PlanError):
                    temporal_plan.ExperimentPlan.from_payload(payload)

    def test_rejects_unknown_fields(self):
        payload = pfx.plan_payload()
        payload["unknown_dimension"] = 3
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.ExperimentPlan.from_payload(payload)
        payload = pfx.plan_payload()
        payload["tiers"][0]["unknown"] = 1
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.ExperimentPlan.from_payload(payload)

    def test_rejects_unknown_dimensions(self):
        for field, value in (
            ("dataset", "r9"),
            ("mode", "value"),
            ("model", "TRANSFORMER"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(protocol.ProtocolError):
                    temporal_plan.ExperimentPlan.from_payload(
                        pfx.plan_payload(**{field: value})
                    )

    def test_v5_parametric_plan_accepts_frozen_range_and_binding(self):
        payload = {
            "schema_version": 1,
            "scientific_version": protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION,
            "dataset": "r1",
            "mode": "count",
            "model": "GRU",
            "protocol_documents": [path for path, _ in protocol.P02_PARAMETRIC_GRU_PROTOCOL_DOCUMENTS],
            "learning_rates": [1e-3, 3e-3, 1e-2],
            "tiers": [
                {
                    "id": "400",
                    "epochs": 400,
                    "diagnostic_epochs": [10, 50, 100, 200, 300, 320, 400],
                    "tail_start_epoch": 320,
                    "tail_end_epoch": 400,
                },
                {
                    "id": "600",
                    "epochs": 600,
                    "diagnostic_epochs": [10, 50, 100, 200, 300, 400, 480, 600],
                    "tail_start_epoch": 480,
                    "tail_end_epoch": 600,
                },
            ],
        }
        plan = temporal_plan.ExperimentPlan.from_payload(payload)
        self.assertEqual(plan.learning_rates, (1e-3, 3e-3, 1e-2))
        self.assertEqual(plan.tier_fit_limit, 8)
        self.assertEqual(temporal_plan.frozen_region_plan().tier_fit_limit, 7)
        self.assertEqual(plan.sha256, temporal_plan.ExperimentPlan.from_snapshot(plan.snapshot()).sha256)
        temporal_plan.require_formal_region_plan(plan)
        v5_config = protocol.FitConfig(
            model="GRU", learning_rate=1e-2, epochs=400,
            diagnostic_epochs=plan.tier("400").diagnostic_epochs,
        )
        self.assertEqual(v5_config.validate(tier=plan.tier("400")).learning_rate, 1e-2)
        cuda_config = protocol.FitConfig(
            model="GRU", learning_rate=1e-3, epochs=400, device="cuda",
            diagnostic_epochs=plan.tier("400").diagnostic_epochs,
        )
        self.assertEqual(
            cuda_config.validate(tier=plan.tier("400")).device, "cuda"
        )
        self.assertEqual(cuda_config.to_payload()["device"], "cuda")
        self.assertNotIn("device", v5_config.to_payload())
        binding = temporal_plan.plan_block(plan, plan.tier("400"))
        stored = checkpoints.best_payload(
            cuda_config, best={}, model_state={}, optimizer_state={},
            scale=1.0, plan=binding,
        )
        with patch.object(Path, "exists", return_value=True), patch.object(torch, "load", return_value=stored):
            self.assertEqual(
                checkpoints.load_best(
                    Path("test-cuda-checkpoint.pt"), expected_config=cuda_config, expected_plan=binding
                )["config"]["device"],
                "cuda",
            )
        legacy_tier = pfx.make_plan().tier("20")
        with self.assertRaises(protocol.ProtocolError):
            protocol.FitConfig(
                model="GRU", learning_rate=1e-2, epochs=20,
                diagnostic_epochs=legacy_tier.diagnostic_epochs,
            ).validate(tier=legacy_tier)
        with self.assertRaises(protocol.ProtocolError):
            protocol.FitConfig(
                model="GRU", learning_rate=1e-3, epochs=20, device="cuda",
                diagnostic_epochs=legacy_tier.diagnostic_epochs,
            ).validate(tier=legacy_tier)

    def test_v5_parametric_plan_rejects_out_of_range_parameters(self):
        payload = {
            "schema_version": 1,
            "scientific_version": protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION,
            "dataset": "region", "mode": "count", "model": "GRU",
            "protocol_documents": [path for path, _ in protocol.P02_PARAMETRIC_GRU_PROTOCOL_DOCUMENTS],
            "learning_rates": [2e-3],
            "tiers": [{"id": "199", "epochs": 199, "diagnostic_epochs": [10, 199],
                       "tail_start_epoch": 159, "tail_end_epoch": 199}],
        }
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.ExperimentPlan.from_payload(payload)

    def test_rejects_duplicate_tier_ids_and_non_increasing_budgets(self):
        duplicate = pfx.SMALL_TIERS + [dict(pfx.SMALL_TIERS[1])]
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.ExperimentPlan.from_payload(
                pfx.plan_payload(tiers=duplicate)
            )
        decreasing = [dict(pfx.SMALL_TIERS[0]), dict(pfx.SMALL_TIERS[0])]
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.ExperimentPlan.from_payload(
                pfx.plan_payload(tiers=decreasing)
            )

    def test_rejects_invalid_epochs_and_diagnostic_points(self):
        cases = {
            "unsorted": [20, 10],
            "out_of_range": [10, 25],
            "missing_final": [10],
            "empty": [],
            "duplicate": [10, 10, 20],
        }
        for name, diagnostics_values in cases.items():
            with self.subTest(case=name):
                tier = dict(pfx.SMALL_TIERS[0])
                tier["diagnostic_epochs"] = diagnostics_values
                with self.assertRaises(temporal_plan.PlanError):
                    temporal_plan.ExperimentPlan.from_payload(
                        pfx.plan_payload(tiers=[tier])
                    )
        for epochs in (0, -1, 1.5, True, "20"):
            with self.subTest(epochs=epochs):
                tier = dict(pfx.SMALL_TIERS[0])
                tier["epochs"] = epochs
                with self.assertRaises((temporal_plan.PlanError, protocol.ProtocolError)):
                    temporal_plan.ExperimentPlan.from_payload(
                        pfx.plan_payload(tiers=[tier])
                    )

    def test_rejects_insufficient_epochs_for_the_cost_sample(self):
        tier = dict(pfx.SMALL_TIERS[0])
        tier.update(epochs=5, diagnostic_epochs=[5], tail_start_epoch=4,
                    tail_end_epoch=5)
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.ExperimentPlan.from_payload(pfx.plan_payload(tiers=[tier]))

    def test_rejects_invalid_tail_endpoints(self):
        cases = {
            "start_after_end": (21, 20),
            "start_equals_end": (20, 20),
            "end_not_budget": (16, 21),
            "zero_start": (0, 20),
            "negative": (-1, 20),
        }
        for name, (start, end) in cases.items():
            with self.subTest(case=name):
                tier = dict(pfx.SMALL_TIERS[0])
                tier["tail_start_epoch"] = start
                tier["tail_end_epoch"] = end
                with self.assertRaises(temporal_plan.PlanError):
                    temporal_plan.ExperimentPlan.from_payload(
                        pfx.plan_payload(tiers=[tier])
                    )

    def test_equivalent_formatting_produces_the_same_configuration_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = pfx.write_plan(root / "a.json")
            payload = pfx.plan_payload()
            reversed_document = {
                "tiers": payload["tiers"],
                "model": payload["model"],
                "mode": payload["mode"],
                "dataset": payload["dataset"],
                "scientific_version": payload["scientific_version"],
                "schema_version": payload["schema_version"],
            }
            second = root / "b.json"
            second.write_text(json.dumps(reversed_document), encoding="utf-8")
            self.assertEqual(
                temporal_plan.ExperimentPlan.load(first).sha256,
                temporal_plan.ExperimentPlan.load(second).sha256,
            )

    def test_frozen_d045_region_configuration_remains_formal(self):
        frozen = temporal_plan.frozen_region_plan()
        self.assertTrue(temporal_plan.is_frozen_region_plan(frozen))
        self.assertEqual(frozen.sha256, temporal_plan.D045_REGION_PLAN_SHA256)
        self.assertEqual([tier.id for tier in frozen.tiers], ["400", "600"])
        tier = frozen.tier("400")
        config = protocol.FitConfig(
            model="GRU", epochs=tier.epochs, diagnostic_epochs=tier.diagnostic_epochs
        )
        runner.require_formal_controls(
            "formal", config, dataset="region", mode="count", plan=frozen, tier=tier,
        )
        with tempfile.TemporaryDirectory() as temporary:
            with pfx.formal_region_policy(Path(temporary)):
                runner.require_formal_controls(
                    "formal", config, dataset="region", mode="count", plan=frozen, tier=tier,
                )
        # A syntactically valid configuration for another supported granularity
        # is never formally authorized.
        other = pfx.make_plan(dataset="r2", model="GRU")
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.require_formal_region_plan(other)
        # Even a region configuration is rejected when it is not the frozen one.
        variant = pfx.make_plan(
            dataset="region",
            tiers=[
                {"id": "200", "epochs": 200, "diagnostic_epochs": [10, 200],
                 "tail_start_epoch": 160, "tail_end_epoch": 200},
            ],
        )
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.require_formal_region_plan(variant)

    def test_formal_entry_rejects_an_unauthorized_configuration_before_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_path = pfx.write_plan(root / "r2.json", dataset="r2", model="GRU")
            output = root / "runs"
            with contextlib.redirect_stdout(io.StringIO()) as output_text, \
                 contextlib.redirect_stderr(io.StringIO()):
                code = cli.main(
                    [
                        "fit", "--purpose", "formal",
                        "--data-name", "r2", "--model", "GRU",
                        "--run-id", "unauthorized", "--output-root", str(output),
                        "--plan", str(plan_path), "--tier", "20",
                    ]
                )
            self.assertNotEqual(code, cli.EXIT_OK, output_text.getvalue())
            self.assertFalse((output / "unauthorized").exists())

    def test_plan_requires_an_explicit_tier_and_matching_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan_path = pfx.write_plan(root / "plan.json")
            base = [
                "fit", "--data-name", "region", "--run-id", "x",
                "--output-root", str(root / "runs"), "--plan", str(plan_path),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(base), cli.EXIT_USAGE)
                self.assertEqual(cli.main(base + ["--tier", "missing"]), cli.EXIT_USAGE)
                wrong = [
                    "fit", "--data-name", "r2", "--run-id", "x",
                    "--output-root", str(root / "runs"), "--plan", str(plan_path),
                    "--tier", "20",
                ]
                self.assertEqual(cli.main(wrong), cli.EXIT_USAGE)
            self.assertFalse((root / "runs" / "x").exists())


class PlanPropagationTests(unittest.TestCase):
    def test_resolved_tier_supplies_budget_diagnostics_and_updates(self):
        frozen = temporal_plan.frozen_region_plan()
        self.assertEqual(frozen.tier("400").updates, 7600)
        self.assertEqual(frozen.tier("600").updates, 11400)
        self.assertEqual(frozen.tier("600").diagnostic_epochs,
                         (10, 50, 100, 200, 300, 400, 600))
        self.assertEqual(
            (frozen.tier("400").tail_start_epoch, frozen.tier("400").tail_end_epoch),
            (320, 400),
        )
        self.assertEqual(
            (frozen.tier("600").tail_start_epoch, frozen.tier("600").tail_end_epoch),
            (480, 600),
        )
        tier = frozen.tier("600")
        with self.assertRaises(protocol.ProtocolError):
            protocol.FitConfig(epochs=400, diagnostic_epochs=tier.diagnostic_epochs).validate(
                tier=tier
            )
        protocol.FitConfig(
            epochs=600, diagnostic_epochs=tier.diagnostic_epochs
        ).validate(tier=tier)

    def test_fit_consumes_the_resolved_tier_and_saves_the_region_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = pfx.make_plan()
            tier = plan.tier("20")
            data = fx.in_memory("region", 3, seed=7)
            result = runner.run_fit(
                {
                    "run_id": "tier-20",
                    "purpose": "development",
                    "operation": "fit",
                    "data_name": "region",
                    "output_root": str(root),
                    "config": protocol.FitConfig(
                        model="GRU", seed=0, learning_rate=1e-3,
                        epochs=tier.epochs, hidden_size=4, layers=1,
                        node_chunk=3, grad_clip=1.0, threads=1,
                        diagnostic_epochs=tier.diagnostic_epochs,
                    ).to_payload(),
                    "roles": {"candidate_role": "confirmation", "repeat_role": "a"},
                    "monitor_interval": 1.0,
                    "argv": ["fixture"],
                    "plan": plan.snapshot(),
                    "tier_id": tier.id,
                },
                data=data,
                sampler=lambda: {"rss_bytes": 0},
            )
            directory = Path(result["run_dir"])
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["tier_epochs"], 20)
            self.assertEqual(result["tier_updates"], 380)
            config_doc = fx.read_json(directory / "config.json")
            self.assertEqual(config_doc["config"]["epochs"], 20)
            self.assertEqual(config_doc["config"]["diagnostic_epochs"], [10, 20])
            self.assertEqual(config_doc["plan"]["plan_sha256"], plan.sha256)
            history = fx.read_json(directory / "history.json")["epochs"]
            self.assertEqual(len(history), 20)
            self.assertEqual(sorted(fx.read_json(directory / "scores.json")),
                             ["10", "20", "best", "init"])
            keys = np.load(directory / "keys.npy")
            np.testing.assert_array_equal(keys, data.node_keys)
            preprocessing = fx.read_json(directory / "preprocessing.json")
            self.assertEqual(preprocessing["elements"], int(3 * 27))
            self.assertAlmostEqual(
                preprocessing["scale"],
                protocol.normalization_scale(
                    float(np.sum(data.signal[:, :27] ** 2, dtype=np.float64)),
                    int(3 * 27),
                ),
            )
            binding = temporal_plan.verify_plan_binding(directory)
            self.assertEqual(binding["tier_id"], "20")
            self.assertEqual(binding["plan_sha256"], plan.sha256)

    def test_validation_selection_uses_original_units_and_earlier_tie(self):
        data = fx.in_memory("region", 3, seed=9)
        arrays = data.fit_arrays()
        config = protocol.FitConfig(
            model="GRU", seed=0, learning_rate=1e-3, epochs=3,
            hidden_size=4, layers=1, node_chunk=3,
        )
        trajectory = engine.Trajectory(arrays, config)
        result = trajectory.run()
        values = [record["validation_MSE"] for record in result.history]
        first_minimum = values.index(min(values))
        self.assertEqual(result.best["epoch"], first_minimum + 1)
        self.assertEqual(result.best["validation"]["MSE"], min(values))

    def test_seed_zero_winner_is_reused_as_repetition_a(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = pfx.make_plan()
            tier = plan.tier("20")
            low = pfx.synthetic_plan_run(
                root, "cand-low", plan, tier.id, seed=0,
                learning_rate=1e-3, candidate_role="screening",
                best_validation=18.0,
            )
            high = pfx.synthetic_plan_run(
                root, "cand-high", plan, tier.id, seed=0,
                learning_rate=3e-3, candidate_role="screening",
                best_validation=19.0,
            )
            block = root / "block"
            payload = pfx.build_selection(block, [low, high], plan, tier.id)
            self.assertEqual(payload["status"], "frozen")
            winner = payload["winner"]
            self.assertEqual(winner["learning_rate"], 1e-3)
            self.assertEqual(
                Path(payload["winner_as_a"]["run_dir"]).resolve(),
                Path(winner["run_dir"]).resolve(),
            )
            a0 = temporal_selection.load_candidate(
                Path(winner["run_dir"]), resolved_plan=plan, tier_id=tier.id
            )
            self.assertEqual(a0.roles["repeat_role"], "a")
            self.assertEqual(a0.tier_id, tier.id)

    def test_learning_rate_tie_prefers_the_smaller_rate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = pfx.make_plan()
            tier = plan.tier("20")
            paths = []
            for index, rate in enumerate(protocol.LR_CANDIDATES):
                paths.append(
                    pfx.synthetic_plan_run(
                        root, f"tie-{index}", plan, tier.id, seed=0,
                        learning_rate=rate, candidate_role="screening",
                        best_validation=18.0,
                    )
                )
            payload = pfx.build_selection(root / "block", paths, plan, tier.id)
            self.assertTrue(payload["tie"])
            self.assertEqual(payload["winner"]["learning_rate"], 1e-3)


class PlanBindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = pfx.make_plan()
        self.tier = self.plan.tier("20")
        self.run = pfx.synthetic_plan_run(
            self.root, "bound", self.plan, self.tier.id
        )

    def test_missing_or_tampered_snapshot_is_rejected(self):
        snapshot = self.run / temporal_plan.PLAN_FILE_NAME
        document = fx.read_json(snapshot)
        document["tiers"][0]["tail_start_epoch"] = 15
        snapshot.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.verify_plan_binding(self.run)
        snapshot.unlink()
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.verify_plan_binding(self.run)

    def test_changed_effective_field_at_the_same_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = pfx.write_plan(Path(temporary) / "plan.json")
            original = temporal_plan.ExperimentPlan.load(path)
            directory = pfx.synthetic_plan_run(
                Path(temporary) / "runs", "same-path", original, "20"
            )
            payload = pfx.plan_payload()
            payload["tiers"][0]["tail_start_epoch"] = 15
            path.write_text(json.dumps(payload), encoding="utf-8")
            changed = temporal_plan.ExperimentPlan.load(path)
            self.assertNotEqual(changed.sha256, original.sha256)
            with self.assertRaises(temporal_plan.PlanError):
                temporal_plan.verify_plan_binding(directory, resolved=changed)
            # The saved evidence still verifies against its own recorded snapshot.
            self.assertEqual(
                temporal_plan.verify_plan_binding(directory)["plan_sha256"],
                original.sha256,
            )

    def test_snapshot_of_another_configuration_is_rejected(self):
        other = pfx.make_plan(
            tiers=[
                {"id": "20", "epochs": 20, "diagnostic_epochs": [10, 20],
                 "tail_start_epoch": 15, "tail_end_epoch": 20},
            ]
        )
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.verify_plan_binding(self.run, resolved=other)
        with self.assertRaises(temporal_plan.PlanError):
            temporal_plan.verify_plan_binding(self.run, tier_id="30")

    def test_cross_version_tier_data_node_split_and_environment_are_rejected(self):
        tier = self.tier
        selection = pfx.build_selection(
            self.root / "block",
            [
                pfx.synthetic_plan_run(
                    self.root, "cand-0", self.plan, tier.id, seed=0,
                    learning_rate=1e-3, candidate_role="screening",
                ),
                pfx.synthetic_plan_run(
                    self.root, "cand-1", self.plan, tier.id, seed=0,
                    learning_rate=3e-3, candidate_role="screening",
                ),
            ],
            self.plan,
            tier.id,
        )
        winner_dir = Path(selection["winner"]["run_dir"])
        a_paths = {
            0: winner_dir,
            1: pfx.synthetic_plan_run(
                self.root, "a1", self.plan, tier.id, seed=1, validation_mae=9.0
            ),
            2: pfx.synthetic_plan_run(
                self.root, "a2", self.plan, tier.id, seed=2, validation_mae=9.0
            ),
        }
        a_runs = {
            seed: diagnostics.load_run_evidence(
                path, resolved_plan=self.plan, tier_id=tier.id
            )
            for seed, path in a_paths.items()
        }
        b_runs = {
            seed: diagnostics.load_run_evidence(
                pfx.synthetic_plan_run(
                    self.root, f"b{seed}", self.plan, tier.id, seed=seed,
                    repeat_role="b", validation_mae=9.0,
                ),
                resolved_plan=self.plan,
                tier_id=tier.id,
            )
            for seed in protocol.SEEDS
        }
        gate = diagnostics.gate_evidence_identity(selection, a_runs, b_runs, tier=tier)
        self.assertNotEqual(gate["status"], "fail", gate["reasons"])
        for field, value in (
            ("data_sha256", "c" * 64),
            ("keys_sha256", "d" * 64),
            ("split", {"name": "different"}),
            ("scientific_version", "P2-effective-training-L6-H3-v3"),
            ("protocol_identity", [{"path": "other", "sha256": "x"}]),
        ):
            with self.subTest(field=field):
                broken = dict(b_runs[1])
                broken[field] = value
                gate = diagnostics.gate_evidence_identity(
                    selection, a_runs, {**b_runs, 1: broken}, tier=tier
                )
                self.assertEqual(gate["status"], "fail", gate["reasons"])
        broken = dict(b_runs[1])
        broken["environment"] = dict(broken["environment"], machine="other")
        gate = diagnostics.gate_repetition(
            a_runs, {**b_runs, 1: broken}, model=self.plan.model,
            dataset=self.plan.dataset,
        )
        self.assertEqual(gate["status"], "fail")

    def test_cross_tier_evidence_cannot_enter_selection(self):
        other = pfx.synthetic_plan_run(
            self.root, "tier-30", self.plan, "30", seed=0,
            learning_rate=1e-3, candidate_role="screening",
        )
        good = pfx.synthetic_plan_run(
            self.root, "tier-20", self.plan, "20", seed=0,
            learning_rate=3e-3, candidate_role="screening",
        )
        with self.assertRaises(protocol.ProtocolError):
            pfx.build_selection(self.root / "block", [other, good], self.plan, "20")


class ResumeBindingTests(unittest.TestCase):
    def test_same_tier_resume_matches_the_uninterrupted_trajectory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = pfx.make_plan()
            tier = plan.tier("20")
            data = fx.in_memory("region", 3, seed=5)
            ledger = resources.Ledger(root / "ledger.json", batch_id="p02-t006")

            def request(run_id, *, operation="fit", parent=None):
                return {
                    "run_id": run_id,
                    "purpose": "development",
                    "operation": operation,
                    "data_name": "region",
                    "output_root": str(root / "runs"),
                    "config": protocol.FitConfig(
                        model="GRU", seed=0, learning_rate=1e-3,
                        epochs=tier.epochs, hidden_size=4, layers=1,
                        node_chunk=3, grad_clip=1.0, threads=1,
                        diagnostic_epochs=tier.diagnostic_epochs,
                    ).to_payload(),
                    "roles": {"candidate_role": "confirmation", "repeat_role": "a"},
                    "monitor_interval": 1.0,
                    "argv": ["fixture"],
                    "plan": plan.snapshot(),
                    "tier_id": tier.id,
                    "ledger_path": str(ledger.path),
                    "batch_id": "p02-t006",
                    **({"parent_dir": parent} if parent else {}),
                }

            reference = runner.run_fit(
                request("reference"), data=data, sampler=lambda: {"rss_bytes": 0}
            )

            def interrupt(trajectory, epoch, window):
                if epoch == 6 and window == 2:
                    raise engine.PauseRequest("synthetic_interrupt")

            parent = runner.run_fit(
                request("parent"), data=data, sampler=lambda: {"rss_bytes": 0},
                after_update=interrupt,
            )
            self.assertEqual(parent["status"], "paused")
            parent_digest = fx.tree_digest(Path(parent["run_dir"]))
            resumed = runner.run_fit(
                request("child", operation="resume", parent=parent["run_dir"]),
                data=data, sampler=lambda: {"rss_bytes": 0},
            )
            self.assertEqual(resumed["status"], "completed")
            self.assertEqual(fx.tree_digest(Path(parent["run_dir"])), parent_digest)
            self.assertEqual(resumed["selected_epoch"], reference["selected_epoch"])
            self.assertEqual(resumed["validation"]["MSE"], reference["validation"]["MSE"])
            child_config = fx.read_json(Path(resumed["run_dir"]) / "config.json")
            self.assertEqual(child_config["parent"]["run_id"], "parent")
            self.assertEqual(child_config["plan"]["tier_id"], tier.id)
            billing = fx.read_json(Path(resumed["run_dir"]) / "billing.json")
            self.assertGreaterEqual(
                billing["trajectory_seconds"], billing["execution_seconds"]
            )
            entries = resources.Ledger(
                ledger.path, batch_id="p02-t006", require_existing=True
            ).payload["entries"]
            self.assertEqual(len({entry["execution_id"] for entry in entries}), len(entries))

    def test_resume_rejects_a_parent_of_another_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = pfx.make_plan()
            other = pfx.make_plan(
                tiers=[
                    {"id": "20", "epochs": 20, "diagnostic_epochs": [10, 20],
                     "tail_start_epoch": 15, "tail_end_epoch": 20},
                ]
            )
            data = fx.in_memory("region", 2, seed=4)
            ledger = resources.Ledger(root / "ledger.json", batch_id="p02-t006")
            common = {
                "purpose": "development",
                "data_name": "region",
                "output_root": str(root / "runs"),
                "config": protocol.FitConfig(
                    model="GRU", seed=0, learning_rate=1e-3, epochs=20,
                    hidden_size=4, layers=1, node_chunk=3, grad_clip=1.0,
                    threads=1, diagnostic_epochs=(10, 20),
                ).to_payload(),
                "roles": {"candidate_role": "confirmation", "repeat_role": "a"},
                "monitor_interval": 1.0,
                "argv": ["fixture"],
                "ledger_path": str(ledger.path),
                "batch_id": "p02-t006",
            }
            parent = runner.run_fit(
                {**common, "run_id": "parent", "operation": "fit",
                 "plan": plan.snapshot(), "tier_id": "20"},
                data=data, sampler=lambda: {"rss_bytes": 0},
            )
            with self.assertRaises(protocol.ProtocolError):
                runner.run_fit(
                    {**common, "run_id": "child", "operation": "resume",
                     "parent_dir": parent["run_dir"],
                     "plan": other.snapshot(), "tier_id": "20"},
                    data=data, sampler=lambda: {"rss_bytes": 0},
                )


class ParametricContinuationTests(unittest.TestCase):
    def test_formal_v5_cli_diagnose_checks_plan_scope_and_saved_ledger(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = temporal_plan.ExperimentPlan.from_payload({
                "schema_version": 1, "scientific_version": protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION,
                "dataset": "region", "mode": "count", "model": "GRU", "learning_rates": [1e-3, 3e-3],
                "tiers": [{"id": "400", "epochs": 400, "diagnostic_epochs": [10, 320, 400],
                           "tail_start_epoch": 320, "tail_end_epoch": 400}],
            })
            ledger = resources.Ledger(root / "ledger.json", batch_id=resources.T006_BATCH_ID)
            ledger.record(execution_id="fixture", run_id="fixture", seconds=1.0)
            budget = ledger.payload_view()
            low, high = [pfx.synthetic_plan_run(
                root, name, plan, "400", candidate_role="screening", learning_rate=rate,
                purpose="formal", budget=budget,
            ) for name, rate in (("low", 1e-3), ("high", 3e-3))]
            block = root / "block"
            pfx.build_selection(block, [low, high], plan, "400", purpose="formal")
            path = pfx.write_plan(root / "plan.json", plan.snapshot())
            destination = root / "diagnose.json"
            command = ["diagnose", "--purpose", "formal", "--block", str(block),
                       "--plan", str(path), "--tier", "400", "--report", str(destination),
                       "--a-run", f"0={low}"]

            with patch.object(resources, "T006_LEDGER_PATH", ledger.path), \
                 patch.object(resources, "T006_LEDGER_ID", budget["ledger_id"]):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(cli.main([*command, "--dataset", "r0"]), cli.EXIT_FAIL)
                self.assertIn("data/model differs from v5 plan", output.getvalue())
                self.assertFalse(destination.exists())
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(command), cli.EXIT_INCOMPLETE)
                result = fx.read_json(destination)["result"]
                self.assertEqual(result["plan"]["plan_sha256"], plan.sha256)
                self.assertEqual(result["gates"]["frozen_evidence_identity"]["status"], "pass")

    def test_v5_cohort_binds_ledger_environment_and_winner_parent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            definition = {
                "schema_version": 1, "scientific_version": protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION,
                "dataset": "region", "mode": "count", "model": "GRU", "learning_rates": [1e-3, 3e-3],
                "tiers": [{"id": str(target), "epochs": target,
                           "diagnostic_epochs": [10, target * 4 // 5, target],
                           "tail_start_epoch": target * 4 // 5, "tail_end_epoch": target}
                          for target in (200, 400)],
            }
            plan = temporal_plan.ExperimentPlan.from_payload(definition)
            original = temporal_plan.ExperimentPlan.from_payload({**definition, "tiers": definition["tiers"][:1]})
            tier = plan.tier("400")
            budget = resources.Ledger(root / "ledger.json", batch_id="v5-cohort-test").payload_view()
            another = resources.Ledger(root / "another.json", batch_id="v5-cohort-test").payload_view()

            def continued_run(name, *, rate=1e-3, seed=0, run_budget=budget):
                path = pfx.synthetic_plan_run(
                    root, name, plan, tier.id, candidate_role="screening" if seed == 0 else "confirmation",
                    seed=seed, learning_rate=rate, budget=run_budget,
                )
                parent = {
                    "run_id": f"{name}-parent", "completed_epoch": 200,
                    "continuation": True, "continuation_start_epoch": 200,
                    "parent_plan_sha256": original.sha256, "target_plan_sha256": plan.sha256,
                    "recovery_sha256": protocol.content_sha256({"run_id": name}),
                }
                for file in ("config.json", "provenance.json"):
                    document = path / file
                    pfx._write(document, {**fx.read_json(document), "parent": parent})
                return path, parent

            low, parent = continued_run("low")
            high, _ = continued_run("high", rate=3e-3)
            mixed_high, _ = continued_run("mixed-high", rate=3e-3, run_budget=another)
            with self.assertRaisesRegex(temporal_selection.SelectionError, "one ledger identity"):
                pfx.build_selection(root / "bad-block", [low, mixed_high], plan, tier.id)
            frozen = pfx.build_selection(root / "block", [low, high], plan, tier.id)
            winner = next(row for row in frozen["candidates"] if row["run_id"] == "low")
            self.assertEqual(winner["cohort_identity"]["parent"], parent)
            self.assertEqual(frozen["ledger"]["ledger_id"], budget["ledger_id"])

            def evidence(path):
                return diagnostics.load_run_evidence(path, resolved_plan=plan, tier_id=tier.id)

            good = evidence(low)
            a1 = evidence(continued_run("a1", seed=1)[0])
            mixed = evidence(continued_run("mixed", seed=1, run_budget=another)[0])
            self.assertEqual(diagnostics.gate_evidence_identity(frozen, {0: good, 1: a1}, {}, tier=tier)["status"], "pass")
            gate = diagnostics.gate_evidence_identity(frozen, {0: good, 1: mixed}, {}, tier=tier)
            self.assertEqual(gate["status"], "fail")
            self.assertTrue(any("ledger identity" in detail for detail in gate["problems"]))
            incompatible_environment = {**a1["cohort_identity"]["environment"], "machine": "another-machine"}
            wrong_runtime = {**a1, "cohort_identity": {**a1["cohort_identity"], "environment": incompatible_environment}}
            gate = diagnostics.gate_evidence_identity(frozen, {0: good, 1: wrong_runtime}, {}, tier=tier)
            self.assertTrue(any("runtime environment differs" in detail for detail in gate["problems"]))

            changed = {**parent, "recovery_sha256": "0" * 64}
            for file in ("config.json", "provenance.json"):
                document = low / file
                pfx._write(document, {**fx.read_json(document), "parent": changed})
            gate = diagnostics.gate_evidence_identity(frozen, {0: evidence(low), 1: a1}, {}, tier=tier)
            self.assertEqual(gate["status"], "fail")
            self.assertTrue(any("parent lineage differs" in detail for detail in gate["problems"]))

    def test_completed_parent_can_continue_to_a_higher_v5_epoch_tier(self):
        root = Path("scratch") / f"temporal-v5-continuation-{uuid.uuid4().hex}"
        root.mkdir(parents=True, exist_ok=False)
        try:
            plan = temporal_plan.ExperimentPlan.from_payload({
                "schema_version": 1,
                "scientific_version": protocol.PARAMETRIC_GRU_SCIENTIFIC_VERSION,
                "dataset": "r0", "mode": "count", "model": "GRU",
                "protocol_documents": [
                    path for path, _ in protocol.P02_PARAMETRIC_GRU_PROTOCOL_DOCUMENTS
                ],
                "learning_rates": [1e-3, 3e-3],
                "tiers": [
                    {"id": "200", "epochs": 200,
                     "diagnostic_epochs": [10, 50, 100, 150, 160, 200],
                     "tail_start_epoch": 160, "tail_end_epoch": 200},
                    {"id": "300", "epochs": 300,
                     "diagnostic_epochs": [10, 110, 240, 300],
                     "tail_start_epoch": 240, "tail_end_epoch": 300},
                    {"id": "400", "epochs": 400,
                     "diagnostic_epochs": [10, 50, 100, 200, 300, 320, 400],
                     "tail_start_epoch": 320, "tail_end_epoch": 400},
                ],
            })
            first_tier = plan.tier("200")
            target_tier = plan.tier("400")
            original = temporal_plan.ExperimentPlan.from_payload({
                **plan.snapshot(), "tiers": [first_tier.to_payload()],
            })
            data = fx.in_memory("r0", 2, seed=73)
            ledger = resources.Ledger(root / "ledger.json", batch_id="p02-t006-v5")
            source_file = Path("benchmark/multivariate_time_series/temporal/protocol.py")
            source_file_path = Path(__file__).resolve().parents[3] / source_file
            source_record = {
                "commit": "synthetic-test-source",
                "dirty": False,
                "files": {source_file.as_posix(): {
                    "path": source_file.as_posix(),
                    "sha256": protocol.sha256_file(source_file_path),
                }},
                "runtime_scope": [source_file.as_posix()],
                "errors": {},
            }

            def request(run_id, tier, *, operation="fit", parent=None, frozen_plan=plan):
                return {
                    "run_id": run_id, "purpose": "development", "operation": operation,
                    "data_name": "r0", "output_root": str(root / "runs"),
                    "config": protocol.FitConfig(
                        model="GRU", seed=0, learning_rate=1e-3,
                        epochs=tier.epochs, hidden_size=4, layers=1,
                        node_chunk=2, grad_clip=1.0, threads=1,
                        diagnostic_epochs=tier.diagnostic_epochs,
                    ).to_payload(),
                    "roles": {"candidate_role": "confirmation", "repeat_role": "a"},
                    "monitor_interval": 1.0, "argv": ["fixture"],
                    "plan": frozen_plan.snapshot(), "tier_id": tier.id,
                    "ledger_path": str(ledger.path), "batch_id": "p02-t006-v5",
                    **({"parent_dir": parent} if parent else {}),
                }

            def pause_at(target_epoch):
                def interrupt(_trajectory, epoch, window):
                    if epoch == target_epoch and window == 0:
                        raise engine.PauseRequest("synthetic interruption")
                return interrupt

            with patch.object(runner.artifacts, "capture_source", return_value=source_record):
                early_parent = runner.run_fit(
                    request("v5-parent-early", first_tier, frozen_plan=original), data=data,
                    sampler=lambda: {"rss_bytes": 0}, after_update=pause_at(3),
                )
                self.assertEqual((early_parent["status"], early_parent["completed_epoch"]), ("paused", 2))
                early_child = runner.run_fit(
                    request("v5-child-early", target_tier, operation="resume",
                            parent=early_parent["run_dir"]),
                    data=data, sampler=lambda: {"rss_bytes": 0}, after_update=pause_at(11),
                )
                self.assertEqual((early_child["status"], early_child["completed_epoch"]), ("paused", 10))
                self.assertEqual(early_child["cost"]["status"], "ok")
                self.assertEqual(early_child["cost"]["epochs"], 400)
                self.assertEqual(early_child["cost"]["sample_epochs"], 10)
                published = checkpoints.load_last(Path(early_child["run_dir"]) / "recovery" / "last.pt")
                self.assertEqual(len(published["ledger"]["trajectory_execution_ids"]), 2)
                restarted = runner.run_fit(
                    request("v5-child-restarted", target_tier, operation="resume",
                            parent=early_child["run_dir"]),
                    data=data, sampler=lambda: {"rss_bytes": 0}, after_update=pause_at(12),
                )
                restarted_evidence = diagnostics.load_run_evidence(
                    Path(restarted["run_dir"]), resolved_plan=plan, tier_id=target_tier.id,
                )
                saved_lineage = restarted_evidence["cohort_identity"]["parent"]
                self.assertEqual(saved_lineage["run_id"], "v5-child-early")
                self.assertEqual(saved_lineage["target_plan_sha256"], plan.sha256)
                self.assertEqual(saved_lineage["continuation_origin"]["run_id"], "v5-parent-early")
                self.assertEqual(restarted_evidence["cohort_identity"]["continuation_plan_sha256"], original.sha256)

                parent = runner.run_fit(
                    request("v5-parent-200", first_tier, frozen_plan=original), data=data,
                    sampler=lambda: {"rss_bytes": 0},
                )
                self.assertEqual(parent["status"], "completed")
                parent_digest = fx.tree_digest(Path(parent["run_dir"]))
                with self.assertRaisesRegex(recovery.RecoveryError, r"missing fixed diagnostics at epochs \[110\]"):
                    runner.run_fit(
                        request("v5-child-missing-score", plan.tier("300"), operation="resume",
                                parent=parent["run_dir"]),
                        data=data, sampler=lambda: {"rss_bytes": 0},
                    )
                self.assertFalse((root / "runs" / "v5-child-missing-score").exists())
                modified = temporal_plan.ExperimentPlan.from_payload({
                    **plan.snapshot(), "learning_rates": [1e-3, 1e-2],
                })
                with self.assertRaisesRegex(recovery.RecoveryError, "may only append higher targets"):
                    runner.run_fit(
                        request("v5-child-changed-plan", target_tier, operation="resume",
                                parent=parent["run_dir"], frozen_plan=modified),
                        data=data, sampler=lambda: {"rss_bytes": 0},
                    )
                self.assertFalse((root / "runs" / "v5-child-changed-plan").exists())
                wrong_data = temporal_data.from_arrays(
                    "r0", fx.r0_keys(2), fx.synthetic_signal(2, seed=74),
                    source_sha256="changed-source",
                )
                with self.assertRaisesRegex(runner.RunnerError, "resume data/protocol identity"):
                    runner.run_fit(
                        request("v5-child-changed-data", target_tier, operation="resume",
                                parent=parent["run_dir"]),
                        data=wrong_data, sampler=lambda: {"rss_bytes": 0},
                    )
                self.assertFalse((root / "runs" / "v5-child-changed-data").exists())
                reference = runner.run_fit(
                    request("v5-reference-400", target_tier), data=data,
                    sampler=lambda: {"rss_bytes": 0},
                )
                continued = runner.run_fit(
                    request("v5-child-400", target_tier, operation="resume",
                            parent=parent["run_dir"]),
                    data=data, sampler=lambda: {"rss_bytes": 0},
                )
            self.assertEqual(continued["status"], "completed")
            self.assertEqual(continued["validation"]["MSE"], reference["validation"]["MSE"])
            self.assertEqual(fx.tree_digest(Path(parent["run_dir"])), parent_digest)
            child_config = fx.read_json(Path(continued["run_dir"]) / "config.json")
            self.assertTrue(child_config["parent"]["continuation"])
            self.assertEqual(child_config["parent"]["completed_epoch"], 200)
            self.assertEqual(child_config["parent"]["parent_plan_sha256"], original.sha256)
            self.assertEqual(child_config["parent"]["target_plan_sha256"], plan.sha256)
            self.assertEqual(child_config["plan"]["tier_id"], "400")
        finally:
            if sys.exc_info()[0] is None:
                shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
