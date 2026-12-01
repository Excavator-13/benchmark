"""Shared stage admission rules, repetition gates and the one-shot transition."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmark.multivariate_time_series.temporal import (
    diagnostics,
    plan as temporal_plan,
    protocol,
    resources,
    runner,
    stages,
)

import temporal_plan_fixtures as pfx
import temporal_fixtures as fx

_UNSET = object()


class StageFixture(unittest.TestCase):
    """A complete synthetic tier with two screening candidates and three a runs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = pfx.make_plan()
        self.tier = self.plan.tier("20")
        self.block = self.root / "block"
        self.ledger = resources.Ledger(self.root / "ledger.json", batch_id="p02-t006")
        self.ledger.record(execution_id="prior", run_id="prior", seconds=0.0)
        self.ridge = pfx.compatible_ridge(dataset=self.plan.dataset)

    def candidates(self, **overrides):
        low = pfx.synthetic_plan_run(
            self.root, "cand-low", self.plan, self.tier.id, seed=0,
            learning_rate=1e-3, candidate_role="screening", best_validation=18.0,
        )
        high = pfx.synthetic_plan_run(
            self.root, "cand-high", self.plan, self.tier.id, seed=0,
            learning_rate=3e-3, candidate_role="screening", best_validation=19.0,
        )
        selection = pfx.build_selection(self.block, [low, high], self.plan, self.tier.id)
        return selection, low, high

    def a_evidence(self, selection, **overrides):
        winner = Path(selection["winner"]["run_dir"])
        mae = overrides.pop("validation_mae", 9.0)
        paths = {
            0: winner,
            1: pfx.synthetic_plan_run(
                self.root, "a1", self.plan, self.tier.id, seed=1,
                validation_mae=mae, **overrides,
            ),
            2: pfx.synthetic_plan_run(
                self.root, "a2", self.plan, self.tier.id, seed=2,
                validation_mae=mae, **overrides,
            ),
        }
        return {
            seed: diagnostics.load_run_evidence(
                path, resolved_plan=self.plan, tier_id=self.tier.id
            )
            for seed, path in paths.items()
        }

    def b_evidence(self, **overrides):
        mae = overrides.pop("validation_mae", 9.0)
        return {
            seed: diagnostics.load_run_evidence(
                pfx.synthetic_plan_run(
                    self.root, f"b{seed}", self.plan, self.tier.id, seed=seed,
                    repeat_role="b", validation_mae=mae, **overrides,
                ),
                resolved_plan=self.plan,
                tier_id=self.tier.id,
            )
            for seed in protocol.SEEDS
        }

    def flat_history(self, epochs=None):
        return [100.0 - 0.001 * index for index in range(epochs or self.tier.epochs)]

    def stage(self, selection, a_runs, b_runs=None, *, ridge=_UNSET, plan=None,
              tier=None, ledger_path=_UNSET):
        plan = plan or self.plan
        tier = tier or self.tier
        return stages.evaluate_stage(
            plan=plan,
            tier=tier,
            selection=selection,
            a_runs=a_runs,
            b_runs=b_runs or {},
            ridge=self.ridge if ridge is _UNSET else ridge,
            ledger_path=self.ledger.path if ledger_path is _UNSET else ledger_path,
            batch_id="p02-t006",
        )


class AStageGateTests(StageFixture):
    def test_every_a_gate_passes_and_b_becomes_eligible(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection, history_values=self.flat_history())
        decision = self.stage(selection, a_runs)
        self.assertEqual(decision["a_stage_status"], "pass", decision["a_stage"])
        self.assertEqual(decision["next"], "b")
        self.assertFalse(decision["learning_ready"])
        self.assertFalse(decision["test_scores_used"])
        for name, status in decision["gates"].items():
            self.assertEqual(status, "pass", name)

    def test_missing_or_incompatible_evidence_blocks_b(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection)
        missing = dict(a_runs)
        missing.pop(2)
        decision = self.stage(selection, missing)
        self.assertEqual(decision["next"], "stop")
        self.assertEqual(decision["a_stage_status"], "incomplete")

        incompatible = dict(self.ridge, data_sha256="e" * 64)
        decision = self.stage(selection, a_runs, ridge=incompatible)
        self.assertEqual(decision["next"], "stop")
        self.assertEqual(
            decision["gates"]["baseline_compatibility"], "fail", decision
        )

        decision = self.stage(selection, a_runs, ridge={})
        self.assertEqual(decision["next"], "stop")
        self.assertEqual(decision["gates"]["baseline_compatibility"], "fail")

        decision = self.stage(selection, a_runs, ridge=None)
        self.assertEqual(decision["next"], "stop")

    def test_zero_baseline_mae_never_passes(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(
            selection, zero_mae=0.0, history_values=self.flat_history()
        )
        decision = self.stage(selection, a_runs)
        self.assertEqual(decision["next"], "stop")
        self.assertEqual(decision["gates"]["beyond_zero_baseline"], "incomplete")
        gate = diagnostics.gate_beyond_zero(a_runs)
        self.assertIn(
            "all-zero target diagnostic", gate["reasons"][0]
        )

    def test_learning_and_zero_thresholds_use_the_inherited_values(self):
        selection, _, _ = self.candidates()
        for best_train, expected in ((9.0, "pass"), (9.001, "fail")):
            with self.subTest(train=best_train):
                a_runs = self.a_evidence(selection, best_train=best_train)
                gate = diagnostics.gate_learning(a_runs)
                self.assertEqual(gate["status"], expected, gate)
        for validation_mae, expected in ((9.5, "pass"), (9.51, "fail")):
            with self.subTest(zero_improvement=validation_mae):
                a_runs = self.a_evidence(selection, validation_mae=validation_mae)
                gate = diagnostics.gate_beyond_zero(a_runs)
                self.assertEqual(gate["status"], expected, gate)

    def test_two_of_three_rule_governs_every_a_gate(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection, history_values=self.flat_history())
        one_bad = dict(a_runs)
        one_bad[1] = dict(a_runs[1], history={"epochs": []})
        self.assertNotEqual(
            diagnostics.gate_a_completeness(one_bad, tier=self.tier)["status"],
            "pass",
        )
        # Two passing seeds satisfy the two-of-three learning rule; three
        # failing seeds do not.
        two_bad = dict(a_runs)
        for seed in (1, 2):
            two_bad[seed] = dict(two_bad[seed], scores=self._weaker_scores(two_bad[seed]))
        self.assertEqual(diagnostics.gate_learning(two_bad)["status"], "fail")
        one_bad_learning = dict(a_runs)
        one_bad_learning[2] = dict(
            one_bad_learning[2], scores=self._weaker_scores(one_bad_learning[2])
        )
        self.assertEqual(
            diagnostics.gate_learning(one_bad_learning)["status"], "pass"
        )

    @staticmethod
    def _weaker_scores(run):
        return {
            **run["scores"],
            "best": {
                **run["scores"]["best"],
                "train": {"MSE": 9.5, "MAE": 3.08},
            },
        }

    def test_configured_tail_endpoints_replace_the_v3_boundaries(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection)
        gate = diagnostics.gate_budget_tail(a_runs, tier=self.tier)
        self.assertEqual(gate["threshold"]["best_through_epoch"], 16)
        self.assertEqual(gate["threshold"]["full_budget_epoch"], 20)
        for row in gate["per_seed"]:
            self.assertEqual(row["cutoff_epoch"], 16)
            self.assertEqual(row["full_budget_epoch"], 20)
        # A 30-epoch tier uses its own endpoints and needs the full history.
        tier30 = self.plan.tier("30")
        payload = dict(a_runs)
        gate = diagnostics.gate_budget_tail(payload, tier=tier30)
        self.assertEqual(gate["status"], "incomplete")
        longer = {
            seed: dict(
                run,
                history={
                    "epochs": run["history"]["epochs"]
                    + [
                        {"epoch": index, "validation_MSE": 1.0}
                        for index in range(21, 31)
                    ]
                },
            )
            for seed, run in a_runs.items()
        }
        gate = diagnostics.gate_budget_tail(longer, tier=tier30)
        self.assertEqual(gate["threshold"]["best_through_epoch"], 24)
        self.assertEqual(gate["threshold"]["full_budget_epoch"], 30)

    def test_one_percent_boundary_and_both_zero(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection)
        first = dict(a_runs[0])
        for value, expected in ((99.0, "pass"), (98.99, "fail")):
            values = [100.0] * 20
            values[-1] = value
            records = [
                {"epoch": index + 1, "validation_MSE": float(values[index])}
                for index in range(20)
            ]
            runs = {**a_runs, 0: dict(first, history={"epochs": records})}
            rows = diagnostics.gate_budget_tail(runs, tier=self.tier)["per_seed"]
            self.assertEqual(rows[0]["status"], expected, rows[0])
        zeros = [
            {"epoch": index + 1, "validation_MSE": 0.0} for index in range(20)
        ]
        runs = {
            seed: dict(run, history={"epochs": zeros})
            for seed, run in a_runs.items()
        }
        gate = diagnostics.gate_budget_tail(runs, tier=self.tier)
        self.assertEqual(gate["status"], "pass")
        for row in gate["per_seed"]:
            self.assertTrue(row["both_zero"])
            self.assertEqual(row["relative"], 0.0)

    def test_two_of_three_rule_for_the_tail_gate(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection)
        passing = [
            {"epoch": index + 1, "validation_MSE": 100.0 - index * 0.001}
            for index in range(20)
        ]
        failing = [
            {"epoch": index + 1, "validation_MSE": 100.0 - index * 0.5}
            for index in range(20)
        ]
        for count, expected in ((1, "pass"), (2, "fail")):
            with self.subTest(failing_seeds=count):
                runs = dict(a_runs)
                for seed in protocol.SEEDS:
                    runs[seed] = dict(
                        runs[seed],
                        history={"epochs": failing if seed < count else passing},
                    )
                self.assertEqual(
                    diagnostics.gate_budget_tail(runs, tier=self.tier)["status"],
                    expected,
                )


class RepetitionGateTests(StageFixture):
    def test_readiness_requires_every_required_pair(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection, history_values=self.flat_history())
        b_runs = self.b_evidence()
        payload = diagnostics.build_diagnostics(
            selection=selection, block_id="block", a_runs=a_runs,
            b_runs=b_runs, ridge=self.ridge, tier=self.tier,
        )
        self.assertEqual(payload["status"], "pass", payload["incomplete_reasons"])
        self.assertTrue(payload["learning_ready"])
        self.assertEqual(payload["plan"]["plan_sha256"], self.plan.sha256)
        self.assertEqual(payload["plan"]["tier_id"], self.tier.id)

        missing = dict(b_runs)
        missing.pop(2)
        payload = diagnostics.build_diagnostics(
            selection=selection, block_id="block", a_runs=a_runs,
            b_runs=missing, ridge=self.ridge, tier=self.tier,
        )
        self.assertFalse(payload["learning_ready"])
        self.assertNotEqual(payload["status"], "pass")
        self.assertIn("incomplete", payload["gates"]["same_condition_repetition"]["status"])

    def test_repetition_tolerance_boundary_and_retained_difference(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection)
        for mae, expected in ((9.000001, "pass"), (9.01, "fail")):
            with self.subTest(b_mae=mae):
                b_runs = self.b_evidence(validation_mae=mae)
                gate = diagnostics.gate_repetition(
                    a_runs, b_runs, model=self.plan.model, dataset=self.plan.dataset
                )
                self.assertEqual(gate["status"], expected, gate)
                row = gate["per_seed"][0]
                self.assertIn("max_absolute_prediction_difference", row["values"])
                if expected == "fail":
                    self.assertIn("exceeds", gate["reasons"][0])

    def test_failed_or_incomplete_pairs_are_retained(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection, history_values=self.flat_history())
        b_runs = self.b_evidence()
        broken = dict(b_runs[1])
        broken["environment"] = dict(broken["environment"], machine="other")
        payload = diagnostics.build_diagnostics(
            selection=selection, block_id="block", a_runs=a_runs,
            b_runs={**b_runs, 1: broken}, ridge=self.ridge, tier=self.tier,
        )
        self.assertFalse(payload["learning_ready"])
        self.assertEqual(payload["gates"]["same_condition_repetition"]["status"], "fail")
        self.assertEqual(payload["status"], "fail")
        self.assertIn("environment", payload["gates"]["same_condition_repetition"]["reasons"][0])


class TransitionTests(StageFixture):
    def _tail_only_flow(self):
        selection, low, high = self.candidates()
        a_runs = self.a_evidence(selection)
        decision = self.stage(selection, a_runs)
        self.assertTrue(decision["tail_only_failure"], decision)
        return selection, a_runs, decision

    def test_tail_only_failure_admits_the_next_configured_tier(self):
        selection, a_runs, decision = self._tail_only_flow()
        self.assertEqual(decision["next"], "next-tier")
        self.assertEqual(decision["cost"]["status"], "ok")
        self.assertEqual(decision["transition"]["from_tier_id"], "20")
        self.assertEqual(decision["transition"]["to_tier_id"], "30")
        self.assertEqual(
            decision["transition"]["transition_id"],
            stages.transition_id(self.plan, "20", "30"),
        )
        self.assertEqual(decision["completed_tier_fits"]["count"], 4)

    def test_a_tail_failure_in_the_final_tier_stops(self):
        single = pfx.make_plan(tiers=[dict(pfx.SMALL_TIERS[0])])
        selection, a_runs, _ = self._tail_only_flow()
        decision = self.stage(selection, a_runs, plan=single, tier=single.tier("20"))
        self.assertEqual(decision["next"], "stop")
        self.assertTrue(decision["tail_only_failure"])
        self.assertIsNone(decision["next_tier"])

    def test_another_failing_or_missing_gate_blocks_the_follow_up(self):
        selection, _, _ = self.candidates()
        a_runs = self.a_evidence(selection, best_train=9.5)
        decision = self.stage(selection, a_runs)
        self.assertEqual(decision["next"], "stop")
        self.assertFalse(decision["tail_only_failure"])
        self.assertIn("definite_learning", decision["reasons"][0])

        complete = self.a_evidence(selection)
        missing = dict(complete)
        missing.pop(1)
        decision = self.stage(selection, missing)
        self.assertEqual(decision["next"], "stop")

    def test_follow_up_needs_a_ledger_and_covering_balance(self):
        selection, a_runs, _ = self._tail_only_flow()
        decision = self.stage(selection, a_runs, ledger_path=None)
        self.assertEqual(decision["next"], "stop")
        # Without an existing ledger there is no priceable matrix either.
        empty = self.root / "missing" / "ledger.json"
        decision = self.stage(selection, a_runs, ledger_path=empty)
        self.assertEqual(decision["next"], "stop")

        tight = resources.Ledger(self.root / "tight.json", batch_id="p02-t006")
        tight.record(execution_id="prior", run_id="prior",
                     seconds=protocol.BATCH_SECONDS - 60)
        decision = self.stage(selection, a_runs, ledger_path=tight.path)
        self.assertEqual(decision["next"], "stop")
        self.assertEqual(decision["cost"]["status"], "fail")
        self.assertIn("exceeds the remaining balance", decision["cost"]["reasons"][0])

    def test_one_shot_transition_cannot_be_reopened(self):
        selection, a_runs, decision = self._tail_only_flow()
        document = {
            "kind": "stage-decision",
            "plan_sha256": self.plan.sha256,
            "tier_id": self.tier.id,
            "decision": decision,
            "transition": decision["transition"],
        }
        document["decision_sha256"] = protocol.content_sha256(document)
        entry = stages.record_transition(
            ledger_path=self.ledger.path,
            batch_id="p02-t006",
            plan=self.plan,
            from_tier=self.tier,
            to_tier=self.plan.tier("30"),
            decision=document,
            cost=decision["cost"],
        )
        self.assertEqual(entry["kind"], "transition")
        self.assertEqual(entry["seconds"], 0.0)
        self.assertIsNotNone(
            stages.find_transition(
                ledger_path=self.ledger.path,
                batch_id="p02-t006",
                plan=self.plan,
                from_tier_id="20",
                to_tier_id="30",
            )
        )
        with self.assertRaises(resources.ResourceError):
            stages.record_transition(
                ledger_path=self.ledger.path,
                batch_id="p02-t006",
                plan=self.plan,
                from_tier=self.tier,
                to_tier=self.plan.tier("30"),
                decision=document,
                cost=decision["cost"],
            )
        # The transition does not consume active budget.
        self.assertEqual(
            resources.Ledger(
                self.ledger.path, batch_id="p02-t006", require_existing=True
            ).active_seconds(),
            0.0,
        )

    def test_admission_must_match_the_recorded_decision_and_tier(self):
        selection, a_runs, decision = self._tail_only_flow()
        document = {
            "kind": "stage-decision",
            "plan_sha256": self.plan.sha256,
            "tier_id": self.tier.id,
            "decision": decision,
            "transition": decision["transition"],
        }
        document["decision_sha256"] = protocol.content_sha256(document)
        admission = dict(document)
        stages.verify_admission(
            admission, plan=self.plan, tier=self.plan.tier("30"),
            expected_next="next-tier",
        )
        with self.assertRaises(protocol.ProtocolError):
            stages.verify_admission(
                admission, plan=self.plan, tier=self.plan.tier("20"),
                expected_next="b",
            )
        other = pfx.make_plan(
            tiers=[
                {"id": "20", "epochs": 20, "diagnostic_epochs": [10, 20],
                 "tail_start_epoch": 15, "tail_end_epoch": 20},
            ]
        )
        with self.assertRaises(protocol.ProtocolError):
            stages.verify_admission(
                admission, plan=other, tier=other.tier("20"),
                expected_next="next-tier",
            )
        tampered = dict(admission, decision_sha256="0" * 64)
        with self.assertRaises(protocol.ProtocolError):
            stages.verify_admission(
                tampered, plan=self.plan, tier=self.plan.tier("20"),
                expected_next="next-tier",
            )

    def test_a_tier_refuses_an_eighth_complete_fit(self):
        self._record_matrix(self.plan, "20", count=7)
        self._assert_matrix_refusal(self.plan, "20", "seven completed matrix fits")

    def test_d045_route_refuses_a_twelfth_fit_with_no_supplied_evidence(self):
        plan = temporal_plan.frozen_region_plan()
        self._record_matrix(plan, "400", count=5)
        self._record_matrix(plan, "600", count=6)
        self._assert_matrix_refusal(plan, "600", "eleven completed fits")

    def _record_matrix(self, plan, tier_id, *, count):
        slots = [
            (0, "screening", "a", 1e-3), (0, "screening", "a", 3e-3),
            (1, "confirmation", "a", 1e-3), (2, "confirmation", "a", 1e-3),
            (0, "confirmation", "b", 1e-3), (1, "confirmation", "b", 1e-3),
            (2, "confirmation", "b", 1e-3),
        ]
        for index, (seed, role, repeat, rate) in enumerate(slots[:count]):
            run_id = f"{tier_id}-prior-{index}"
            directory = pfx.synthetic_plan_run(
                self.root, run_id, plan, tier_id, seed=seed, learning_rate=rate,
                candidate_role=role, repeat_role=repeat, budget=self.ledger.payload_view(),
            )
            runner.record_matrix_completion(
                self.ledger, {"execution_id": run_id}, directory, plan, plan.tier(tier_id), 1,
            )

    def _assert_matrix_refusal(self, plan, tier_id, reason):
        tier = plan.tier(tier_id)
        with self.assertRaisesRegex(protocol.ProtocolError, reason):
            runner.run_fit({
                "run_id": "excess", "purpose": "development",
                "data_name": plan.dataset, "output_root": str(self.root / "runs"),
                "config": protocol.FitConfig(
                    epochs=tier.epochs, diagnostic_epochs=tier.diagnostic_epochs,
                    seed=2,
                ).to_payload(),
                "roles": {"candidate_role": "confirmation", "repeat_role": "b"},
                "plan": plan.snapshot(), "tier_id": tier.id,
                "ledger_path": str(self.ledger.path), "batch_id": self.ledger.batch_id,
            }, data=fx.in_memory(plan.dataset, 2))
        self.assertFalse((self.root / "runs" / "excess").exists())

    def test_d045_route_bounds(self):
        frozen = temporal_plan.frozen_region_plan()
        self.assertEqual(temporal_plan.MAX_TIER_FITS, 7)
        self.assertEqual(temporal_plan.MAX_FOLLOW_UP_FITS, 11)
        self.assertEqual(
            [tier.epochs for tier in frozen.tiers], [400, 600]
        )
        # Four completed 400-epoch fits are the tail-only route's cost.
        selection, a_runs, _ = self._tail_only_flow()
        counts = stages.count_completed_tier_fits(selection, a_runs, {})
        self.assertEqual(counts["count"], 4)
        b_runs = self.b_evidence()
        counts = stages.count_completed_tier_fits(selection, a_runs, b_runs)
        self.assertEqual(counts["count"], 7)


if __name__ == "__main__":
    unittest.main()
