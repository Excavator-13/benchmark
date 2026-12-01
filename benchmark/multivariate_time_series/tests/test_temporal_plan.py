"""Staged configuration: validation, propagation and evidence identity."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import temporal_fixtures as fx
import temporal_plan_fixtures as pfx
from benchmark.multivariate_time_series.temporal import (
    cli,
    diagnostics,
    engine,
    plan as temporal_plan,
    protocol,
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

    def test_frozen_d045_region_configuration_is_the_only_formal_profile(self):
        frozen = temporal_plan.frozen_region_plan()
        self.assertTrue(temporal_plan.is_frozen_region_plan(frozen))
        self.assertEqual(frozen.sha256, temporal_plan.D045_REGION_PLAN_SHA256)
        self.assertEqual([tier.id for tier in frozen.tiers], ["400", "600"])
        tier = frozen.tier("400")
        config = protocol.FitConfig(
            model="GRU", epochs=tier.epochs, diagnostic_epochs=tier.diagnostic_epochs
        )
        with self.assertRaisesRegex(protocol.ProtocolError, "draft"):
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


if __name__ == "__main__":
    unittest.main()
