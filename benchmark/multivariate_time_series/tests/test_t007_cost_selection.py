"""Cost ledger arithmetic, validation alpha selection and admission freeze."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark.multivariate_time_series.published_graph_comparison import cost
from benchmark.multivariate_time_series.published_graph_comparison import protocol
from benchmark.multivariate_time_series.published_graph_comparison import selection


def _sample(method: str, *, alpha: float = 1.0, t10: float = 10.0, steady: float = 0.01, target: int = 400) -> dict:
    condition = protocol.Condition("r0", method, alpha, 0, "a", 0 if method == protocol.METHOD_SHUFFLED else None)
    return {
        "condition": condition.identity_payload(),
        "condition_slug": condition.slug(),
        "T10": t10,
        "steady_state_median_6_10": steady,
        "projected_fit_seconds": cost.project_fit_seconds(t10, steady, target),
        "target_epochs": target,
        "resume_epoch": 10,
    }


def _samples(**overrides) -> list:
    return [
        _sample(protocol.METHOD_SELF, alpha=0.0, **overrides),
        _sample(protocol.METHOD_PUBLISHED, alpha=1.0, **overrides),
        _sample(protocol.METHOD_SHUFFLED, alpha=1.0, **overrides),
    ]


def _array_hash(array: np.ndarray) -> str:
    import hashlib

    value = np.ascontiguousarray(np.asarray(array, dtype="<f8"))
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def _record(
    condition: protocol.Condition,
    *,
    mse: float,
    mae: float | None = None,
    learning: bool = True,
    tail: bool = True,
    prediction: np.ndarray | None = None,
    status: str = "completed",
    history_epochs: int = 10,
    budget_epochs: int = 10,
) -> dict:
    prediction = np.zeros((1, 3, 3)) if prediction is None else prediction
    mae = mse if mae is None else mae
    return {
        "kind": "t007-fit",
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": condition.dataset,
        "method": condition.method,
        "alpha": float(condition.alpha),
        "model_seed": int(condition.model_seed),
        "graph_seed": condition.graph_seed,
        "repeat": condition.repeat,
        "condition": condition.identity_payload(),
        "condition_id": condition.condition_id(),
        "status": status,
        "scale": 1.0,
        "best": {
            "validation_MSE": float(mse),
            "validation_MAE": float(mae),
            "epoch": 10,
            "reproduction": {"status": "pass"},
        },
        "validation": {
            "MSE": float(mse),
            "MAE": float(mae),
            "prediction_sha256": _array_hash(prediction),
            "shape": list(prediction.shape),
        },
        "fit_diagnostics": {
            "fit_learning_passes": bool(learning),
            "graph_anomaly": {"flagged": False},
            "checks": {"tail_improvement_at_most_1pct": bool(tail)},
        },
        "parameter_report": {"observed": 3459},
        "history_epochs": int(history_epochs),
        "budget_epochs": int(budget_epochs),
        "warnings": [],
    }


def _cohort(dataset: str = "r0", *, mse=10.0):
    records_a = []
    records_b = []
    preds_a = {}
    preds_b = {}
    for condition in protocol.condition_matrix(dataset):
        if condition.repeat != "a":
            continue
        prediction_a = np.full((1, 3, 3), mse)
        record_a = _record(condition, mse=mse, prediction=prediction_a)
        record_b = _record(
            protocol.Condition(
                condition.dataset,
                condition.method,
                condition.alpha,
                condition.model_seed,
                "b",
                condition.graph_seed,
            ),
            mse=mse,
            prediction=prediction_a.copy(),
        )
        records_a.append(record_a)
        records_b.append(record_b)
        preds_a[condition.slug()] = prediction_a
        preds_b[condition.slug()] = prediction_a.copy()
    return records_a, records_b, preds_a, preds_b


class CostArithmeticTests(unittest.TestCase):
    def test_projection_formula(self) -> None:
        self.assertEqual(cost.project_fit_seconds(100.0, 1.0, 400), 880.0)
        self.assertEqual(cost.project_fit_seconds(100.0, 1.0, 600), 1280.0)
        with self.assertRaises(protocol.ProtocolError):
            cost.project_fit_seconds(1.0, 1.0, 5)

    def test_steady_median_requires_epochs_six_to_ten(self) -> None:
        epochs = {epoch: float(epoch) for epoch in range(1, 11)}
        self.assertEqual(cost.second_sample(epochs), 8.0)
        with self.assertRaises(protocol.ProtocolError):
            cost.second_sample({epoch: 1.0 for epoch in range(1, 10)})

    def test_sample_record_flags_limits(self) -> None:
        condition = protocol.Condition("r0", protocol.METHOD_SELF, 0.0, 0, "a")
        sample = cost.sample_record(
            condition=condition,
            t10=100.0,
            epoch_seconds={epoch: 1.0 for epoch in range(1, 11)},
            checkpoint="last.pt",
            target_epochs=400,
        )
        self.assertTrue(sample["within_sample_limit"])
        self.assertTrue(sample["within_single_limit"])
        slow = cost.sample_record(
            condition=condition,
            t10=1000.0,
            epoch_seconds={epoch: 1.0 for epoch in range(1, 11)},
            checkpoint="last.pt",
            target_epochs=400,
        )
        self.assertFalse(slow["within_sample_limit"])


class LedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-ledger-")
        self.path = Path(self.temporary.name) / "ledger.json"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_a_segment_is_billed_once(self) -> None:
        ledger = cost.Ledger(path=self.path)
        self.assertTrue(
            ledger.charge("sample:x", seconds=10.0, kind="sample", dataset="r0")
        )
        self.assertFalse(
            ledger.charge("sample:x", seconds=10.0, kind="sample", dataset="r0")
        )
        self.assertEqual(ledger.used_seconds("r0"), 10.0)
        ledger.save()
        reloaded = cost.Ledger.load(self.path)
        self.assertEqual(reloaded.used_seconds("r0"), 10.0)
        self.assertEqual(reloaded.segment_count(), 1)

    def test_per_dataset_totals_add_up(self) -> None:
        ledger = cost.Ledger(path=self.path)
        ledger.charge("a", seconds=5.0, kind="fit", dataset="r0")
        ledger.charge("b", seconds=7.0, kind="fit", dataset="region")
        self.assertEqual(ledger.used_seconds("r0"), 5.0)
        self.assertEqual(ledger.used_seconds("region"), 7.0)
        self.assertEqual(ledger.used_seconds(), 12.0)

    def test_ledger_refuses_an_unknown_version(self) -> None:
        self.path.write_text(
            '{"kind": "t007-ledger", "scientific_version": "other"}', encoding="utf-8"
        )
        with self.assertRaises(protocol.ProtocolError):
            cost.Ledger.load(self.path)


class CostAdmissionTests(unittest.TestCase):
    def _decide(self, *, dataset="r0", samples=None, ledger=None, resources=None, previous=None, projections=None):
        ledger = ledger or cost.Ledger()
        return cost.assess_admission(
            dataset=dataset,
            samples=samples or _samples(),
            remaining_conditions=protocol.condition_matrix(dataset),
            ledger=ledger,
            resource_gate=resources or {"status": "pass"},
            dataset_projections=projections or {},
            previous_evidence=previous or {},
        )

    def test_three_passing_samples_admit_the_matrix(self) -> None:
        decision = self._decide()
        self.assertTrue(decision["admitted"])
        self.assertEqual(decision["checks"]["samples"]["self"]["status"], "pass")
        self.assertEqual(decision["checks"]["group_projection"]["status"], "pass")

    def test_missing_sample_blocks_the_gate(self) -> None:
        decision = self._decide(samples=_samples()[:2])
        self.assertFalse(decision["admitted"])

    def test_sample_over_the_ten_epoch_limit_blocks(self) -> None:
        decision = self._decide(samples=_samples(t10=1000.0))
        self.assertFalse(decision["admitted"])

    def test_group_and_cumulative_limits_are_enforced(self) -> None:
        ledger = cost.Ledger()
        ledger.charge("used", seconds=8 * 3600, kind="fit", dataset="r0")
        decision = self._decide(ledger=ledger)
        self.assertFalse(decision["admitted"])
        self.assertEqual(decision["checks"]["group_projection"]["status"], "fail")
        cumulative = self._decide(
            projections={"region": 70 * 3600, "r1": 70 * 3600}
        )
        self.assertFalse(cumulative["admitted"])
        self.assertEqual(cumulative["checks"]["cumulative_projection"]["status"], "fail")

    def test_resource_failure_blocks(self) -> None:
        decision = self._decide(resources={"status": "fail", "problems": ["disk"]})
        self.assertFalse(decision["admitted"])
        self.assertIn("resource gate", " ".join(decision["problems"]))

    def test_previous_granularity_evidence_is_required(self) -> None:
        self.assertFalse(self._decide(dataset="region")["admitted"])
        self.assertTrue(
            self._decide(
                dataset="region", previous={"r0": {"status": "pass"}}
            )["admitted"]
        )
        self.assertFalse(
            self._decide(
                dataset="region", previous={"r0": {"status": "fail"}}
            )["admitted"]
        )

    def test_decision_is_machine_readable_and_hashed(self) -> None:
        decision = self._decide()
        self.assertEqual(decision["kind"], "t007-cost-decision")
        self.assertTrue(decision["decision_id"])
        self.assertTrue(decision["matrix_may_expand"])
        self.assertIsNone(decision["pause"])


class AlphaSelectionTests(unittest.TestCase):
    def _records(self, published, shuffled):
        records = []
        for condition in protocol.condition_matrix("r0"):
            if condition.repeat != "a":
                continue
            if condition.method == protocol.METHOD_SELF:
                mse = 100.0
            elif condition.method == protocol.METHOD_PUBLISHED:
                mse = published[condition.alpha]
            else:
                mse = shuffled[(condition.alpha, condition.graph_seed)]
            records.append(_record(condition, mse=mse))
        return records

    def test_hierarchical_average_and_selection(self) -> None:
        published = {0.5: 8.0, 1.0: 7.0}
        shuffled = {
            (0.5, 0): 10.0,
            (0.5, 1): 10.0,
            (0.5, 2): 10.0,
            (1.0, 0): 9.0,
            (1.0, 1): 9.0,
            (1.0, 2): 9.0,
        }
        record = selection.select_alpha(self._records(published, shuffled))
        self.assertEqual(record["selected_alpha"], 1.0)
        self.assertEqual(record["sensitivity_alpha"], 0.5)
        cell = record["table"]["alpha=1.0:seed=0"]
        self.assertEqual(cell["shuffled_mean"], 9.0)
        self.assertEqual(cell["combined"], 8.0)
        self.assertEqual(record["scores"][1]["score"], 8.0)

    def test_exact_tie_keeps_the_smaller_alpha(self) -> None:
        published = {0.5: 9.0, 1.0: 8.0}
        shuffled = {
            (0.5, 0): 9.0,
            (0.5, 1): 9.0,
            (0.5, 2): 9.0,
            (1.0, 0): 10.0,
            (1.0, 1): 10.0,
            (1.0, 2): 10.0,
        }
        record = selection.select_alpha(self._records(published, shuffled))
        self.assertEqual(record["selected_alpha"], 0.5)
        self.assertTrue(record["tie"]["tied"])

    def test_missing_condition_is_refused(self) -> None:
        records = [
            record
            for record in self._records(
                {0.5: 8.0, 1.0: 7.0},
                {(alpha, seed): 9.0 for alpha in protocol.FUSION_ALPHAS for seed in protocol.SHUFFLE_SEEDS},
            )
            if not (record["method"] == protocol.METHOD_SHUFFLED and record["graph_seed"] == 2)
        ]
        with self.assertRaises(protocol.ProtocolError):
            selection.select_alpha(records)

    def test_b_never_enters_the_selection(self) -> None:
        published = {0.5: 8.0, 1.0: 7.0}
        shuffled = {
            (alpha, seed): (10.0 if alpha == 0.5 else 9.0)
            for alpha in protocol.FUSION_ALPHAS
            for seed in protocol.SHUFFLE_SEEDS
        }
        selected = selection.select_alpha(self._records(published, shuffled))
        self.assertEqual(selected["selected_alpha"], 1.0)
        self.assertFalse(selected["b_used"])


class AdmissionTests(unittest.TestCase):
    def _build(self, *, mutate=None):
        records_a, records_b, preds_a, preds_b = _cohort()
        if mutate:
            mutate(records_a, records_b, preds_a, preds_b)
        return selection.build_admission(
            dataset="r0",
            records=records_a,
            records_b=records_b,
            predictions_a=preds_a,
            predictions_b=preds_b,
            device="cpu",
            created_at="2026-12-11T00:00:00+0800",
        )

    def test_complete_cohort_passes_and_freezes(self) -> None:
        admission = self._build()
        self.assertEqual(admission["status"], "pass", admission["cohort_problems"])
        self.assertEqual(admission["cohort"]["observed_a"], 27)
        self.assertEqual(admission["cohort"]["observed_b"], 27)
        self.assertTrue(admission["frozen"])
        self.assertFalse(admission["test_observations_used"])
        self.assertTrue(admission["admission_id"])

    def test_missing_b_pair_blocks_admission(self) -> None:
        def mutate(records_a, records_b, preds_a, preds_b):
            records_b.pop()

        admission = self._build(mutate=mutate)
        self.assertEqual(admission["status"], "fail")
        self.assertTrue(any("missing b" in value for value in admission["cohort_problems"]))

    def test_repetition_tolerance_is_enforced(self) -> None:
        def mutate(records_a, records_b, preds_a, preds_b):
            records_b[0]["validation"]["MAE"] = 1000.0

        admission = self._build(mutate=mutate)
        self.assertEqual(admission["status"], "fail")
        self.assertEqual(admission["repetition"]["status"], "fail")

    def test_incomplete_history_blocks(self) -> None:
        def mutate(records_a, records_b, preds_a, preds_b):
            records_a[0]["history_epochs"] = 9

        admission = self._build(mutate=mutate)
        self.assertEqual(admission["status"], "fail")

    def test_learning_gate_blocks_without_fresh_self_evidence(self) -> None:
        def mutate(records_a, records_b, preds_a, preds_b):
            for record in records_a:
                if record["method"] == protocol.METHOD_SELF:
                    record["fit_diagnostics"]["fit_learning_passes"] = False

        admission = self._build(mutate=mutate)
        self.assertEqual(admission["status"], "fail")

    def test_nonfinite_validation_score_is_refused(self) -> None:
        def mutate(records_a, records_b, preds_a, preds_b):
            records_a[3]["best"]["validation_MSE"] = float("nan")

        with self.assertRaises(protocol.ProtocolError):
            self._build(mutate=mutate)

    def test_tampered_admission_is_rejected(self) -> None:
        records_a, records_b, preds_a, preds_b = _cohort()
        admission = selection.build_admission(
            dataset="r0",
            records=records_a,
            records_b=records_b,
            predictions_a=preds_a,
            predictions_b=preds_b,
            device="cpu",
            created_at="2026-12-11T00:00:00+0800",
        )
        tampered = dict(admission)
        tampered["selection"] = dict(admission["selection"])
        tampered["selection"]["selected_alpha"] = 1.0 if admission["selection"]["selected_alpha"] == 0.5 else 0.5
        verification = selection.verify_admission(
            tampered,
            dataset="r0",
            records=records_a + records_b,
            predictions_a=preds_a,
            predictions_b=preds_b,
            device="cpu",
        )
        self.assertEqual(verification["status"], "fail")

    def test_b_scores_cannot_change_the_selected_alpha(self) -> None:
        records_a, records_b, preds_a, preds_b = _cohort()
        admission = selection.build_admission(
            dataset="r0",
            records=records_a,
            records_b=records_b,
            predictions_a=preds_a,
            predictions_b=preds_b,
            device="cpu",
            created_at="2026-12-11T00:00:00+0800",
        )
        for record in records_b:
            record["best"]["validation_MSE"] = 1e12
        reselected = selection.select_alpha(records_a)
        self.assertEqual(
            reselected["selected_alpha"], admission["selection"]["selected_alpha"]
        )


if __name__ == "__main__":
    unittest.main()
