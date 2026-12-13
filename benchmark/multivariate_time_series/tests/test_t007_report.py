"""Four-window report arithmetic, group claims and saved recomputation."""

from __future__ import annotations

import unittest

import numpy as np

from benchmark.multivariate_time_series.published_graph_comparison import protocol
from benchmark.multivariate_time_series.published_graph_comparison import report as t007_report


NODES = 9
WINDOWS = protocol.TEST_STARTS
SHAPE = (len(WINDOWS), NODES, protocol.HORIZON)


def _labels(value: float = 1.0) -> np.ndarray:
    return np.full(SHAPE, value, dtype=np.float64)


def _selection(selected: float = 1.0) -> dict:
    return {
        "selected_alpha": float(selected),
        "sensitivity_alpha": 0.5 if selected == 1.0 else 1.0,
        "scores": [
            {"alpha": 0.5, "score": 1.0},
            {"alpha": 1.0, "score": 2.0},
        ],
    }


def _admission() -> dict:
    return {
        "admission_id": "a" * 64,
        "evidence_sha256": "b" * 64,
        "test_observations_used": False,
    }


def _masks() -> dict:
    high = np.zeros(NODES, dtype=bool)
    high[:2] = True
    return {
        "activity_high": high,
        "activity_low": ~high,
        "has_nonself_neighbor": np.array([True, True, True] + [False] * 6),
        "no_nonself_neighbor": np.array([False] * 3 + [True] * 6),
    }


def _predictions(
    *,
    published: float = 1.0,
    self_value: float = 1.1,
    shuffled: float = 1.05,
    last_value: float = 0.9,
    ridge: float = 1.3,
    group_values: bool = False,
) -> dict:
    labels = _labels()
    predictions = {}
    for seed in protocol.MODEL_SEEDS:
        predictions[t007_report.predict_key(protocol.METHOD_SELF, 0.0, seed)] = np.full(
            SHAPE, self_value
        )
        for alpha in protocol.FUSION_ALPHAS:
            predictions[t007_report.predict_key(protocol.METHOD_PUBLISHED, alpha, seed)] = np.full(
                SHAPE, published
            )
            for graph_seed in protocol.SHUFFLE_SEEDS:
                predictions[
                    t007_report.predict_key(protocol.METHOD_SHUFFLED, alpha, seed, graph_seed)
                ] = np.full(SHAPE, shuffled)
    if group_values:
        high = _masks()["activity_high"]
        for seed in protocol.MODEL_SEEDS:
            for alpha in protocol.FUSION_ALPHAS:
                array = np.full(SHAPE, 1.2)
                array[:, high, :] = 1.0
                predictions[t007_report.predict_key(protocol.METHOD_PUBLISHED, alpha, seed)] = array
    predictions["LastValue"] = np.full(SHAPE, last_value)
    predictions["SharedRidge"] = np.full(SHAPE, ridge)
    return predictions


def _build(predictions=None, **kwargs):
    predictions = predictions or _predictions()
    return t007_report.build_report(
        dataset="r0",
        node_keys=np.arange(NODES, dtype=np.int64).reshape(-1, 1),
        test_inputs=np.zeros((len(WINDOWS), NODES, protocol.INPUT_LENGTH)),
        test_targets=_labels(),
        predictions=predictions,
        selection=_selection(),
        admission=_admission(),
        coverage=_masks()["has_nonself_neighbor"],
        activity_masks={
            "activity_high": _masks()["activity_high"],
            "activity_low": _masks()["activity_low"],
        },
        evidence_identity={"run_id": "fixture"},
        created_at="2026-12-11T00:00:00+0800",
    )


class ReportGridTests(unittest.TestCase):
    def test_same_grid_masks_and_counts(self) -> None:
        report = _build()
        self.assertEqual(report["grid"]["windows"], list(WINDOWS))
        self.assertEqual(report["grid"]["nodes"], NODES)
        self.assertEqual(report["grid"]["elements"], int(np.prod(SHAPE)))
        self.assertTrue(report["grid"]["same_labels_and_masks_for_every_method"])
        method = report["methods"]["self-a0-s0"]
        self.assertEqual(int(method["overall"]["elements"]), int(np.prod(SHAPE)))
        for name in ("activity_high", "activity_low", "has_nonself_neighbor", "no_nonself_neighbor"):
            group = method["groups"][name]
            self.assertIn("nodes", group)
            self.assertIn("elements", group)
            self.assertAlmostEqual(
                float(group["elements"]),
                float(group["nodes"] * protocol.HORIZON * len(WINDOWS)),
            )
        coverage_groups = [
            method["groups"]["has_nonself_neighbor"],
            method["groups"]["no_nonself_neighbor"],
        ]
        self.assertAlmostEqual(
            sum(float(group["element_share"]) for group in coverage_groups), 1.0
        )

    def test_per_window_and_horizon_metrics_are_present(self) -> None:
        report = _build()
        method = report["methods"]["self-a0-s0"]
        self.assertEqual(
            sorted(method["windows"]), sorted(f"start_{start}" for start in WINDOWS)
        )
        self.assertEqual(sorted(method["horizons"]), ["h1", "h2", "h3"])

    def test_negative_prediction_and_clipping_sensitivity_are_saved(self) -> None:
        predictions = _predictions(published=-1.0)
        report = _build(predictions)
        method = report["methods"]["published-a1-s0"]
        self.assertGreater(method["negative_prediction_ratio"], 0.9)
        self.assertLess(
            method["clipping_sensitivity"]["MAE"],
            method["overall"]["MAE"],
        )

    def test_reference_differences_are_reported(self) -> None:
        report = _build()
        difference = report["reference_differences"]["self-a0-s0"]
        self.assertAlmostEqual(difference["MAE_minus_LastValue"], 0.1 - 0.1)
        self.assertAlmostEqual(difference["MSE_minus_SharedRidge"], 0.01 - 0.09)

    def test_baseline_identity_must_be_present(self) -> None:
        predictions = _predictions()
        predictions.pop("SharedRidge")
        with self.assertRaises(protocol.ProtocolError):
            _build(predictions)


class BenefitRuleTests(unittest.TestCase):
    def test_positive_benefit_passes_the_overall_rule(self) -> None:
        report = _build()
        benefit = report["benefit"]
        self.assertEqual(benefit["alpha"], 1.0)
        self.assertTrue(benefit["passes_vs_self"])
        self.assertTrue(benefit["passes_vs_shuffled"])
        self.assertTrue(benefit["rmse_constraint"]["passes"])
        self.assertTrue(benefit["overall_improvement"])
        self.assertEqual(report["claim"]["scope"], "overall")

    def test_zero_or_negative_benefit_is_a_valid_failed_result(self) -> None:
        report = _build(_predictions(published=1.2))
        benefit = report["benefit"]
        self.assertFalse(benefit["passes_vs_self"])
        self.assertFalse(benefit["overall_improvement"])
        self.assertEqual(report["claim"]["scope"], "none")
        self.assertNotIn("status", report)

    def test_group_only_benefit_limits_the_claim_scope(self) -> None:
        report = _build(_predictions(group_values=True))
        benefit = report["benefit"]
        self.assertFalse(benefit["overall_improvement"])
        self.assertIn("activity_high", benefit["qualified_groups"])
        self.assertTrue(report["claim"]["scope"].startswith("groups:"))
        self.assertFalse(report["claim"]["overall_improvement"])

    def test_rmse_degradation_can_fail_an_otherwise_passing_benefit(self) -> None:
        predictions = _predictions(published=1.0, self_value=1.2, shuffled=1.1)
        published_key = t007_report.predict_key(protocol.METHOD_PUBLISHED, 1.0, 0)
        array = np.full(SHAPE, 1.0)
        array.reshape(-1)[0] = 2.1
        predictions[published_key] = array
        for seed in (1, 2):
            predictions[t007_report.predict_key(protocol.METHOD_PUBLISHED, 1.0, seed)] = array.copy()
        report = _build(predictions)
        benefit = report["benefit"]
        self.assertFalse(benefit["rmse_constraint"]["passes"])
        self.assertFalse(benefit["overall_improvement"])

    def test_sensitivity_alpha_is_reported(self) -> None:
        report = _build()
        self.assertEqual(report["sensitivity"]["alpha"], 0.5)
        self.assertIn("median_benefit_vs_self", report["sensitivity"])


class RecomputeTests(unittest.TestCase):
    def _recompute(self, report, predictions):
        masks = _masks()
        return t007_report.recompute_report(
            report,
            predictions,
            node_keys=np.arange(NODES, dtype=np.int64).reshape(-1, 1),
            test_inputs=np.zeros((len(WINDOWS), NODES, protocol.INPUT_LENGTH)),
            test_targets=_labels(),
            selection=report["selection"],
            coverage=masks["has_nonself_neighbor"],
            activity_masks={
                "activity_high": masks["activity_high"],
                "activity_low": masks["activity_low"],
            },
            evidence_identity={"run_id": "fixture"},
        )

    def test_saved_report_recomputes_without_raw_data(self) -> None:
        predictions = _predictions()
        report = _build(predictions)
        # Pass only saved evidence: no model or raw-observation access.
        result = self._recompute(report, predictions)
        self.assertEqual(result["status"], "pass", result["problems"])
        self.assertEqual(result["recomputed_report_id"], report["report_id"])

    def test_tampered_prediction_fails_recomputation(self) -> None:
        predictions = _predictions()
        report = _build(predictions)
        predictions["self-a0-s0"] = predictions["self-a0-s0"] + 0.5
        result = self._recompute(report, predictions)
        self.assertEqual(result["status"], "fail")

    def test_tampered_report_is_detected(self) -> None:
        predictions = _predictions()
        report = _build(predictions)
        report["methods"]["self-a0-s0"]["overall"]["MAE"] = 0.0
        result = self._recompute(report, predictions)
        self.assertEqual(result["status"], "fail")


if __name__ == "__main__":
    unittest.main()
