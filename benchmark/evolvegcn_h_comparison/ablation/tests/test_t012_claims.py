"""T012 paired benefit and conclusion-scope tests (task 4.4 claim rules)."""

from __future__ import annotations

import unittest

from benchmark.evolvegcn_h_comparison.ablation import claims as ab_claims
from benchmark.evolvegcn_h_comparison.ablation import protocol as ab_protocol


def _block(seed: int, a_mae: float, b_mae: float, c_maes, b_rmse: float, lv_rmse: float, groups=None):
    groups = groups or {}

    def _group(name: str):
        return {name: groups.get(name)} if name in groups else {}

    return {
        "A": {"MAE": a_mae, "RMSE": a_mae, "groups": _group("A")},
        "B": {"MAE": b_mae, "RMSE": b_rmse, "groups": _group("B")},
        "C": [
            {"graph_seed": index, "MAE": mae, "RMSE": mae, "groups": _group("C")}
            for index, mae in enumerate(c_maes)
        ],
        "LastValue": {"RMSE": lv_rmse},
    }


def _inputs(per_seed):
    return {
        "seeds": [0, 1, 2],
        "group_names": list(ab_claims.GROUPS),
        "per_seed": {str(k): v for k, v in per_seed.items()},
    }


class ClaimTests(unittest.TestCase):
    def test_overall_gain_uses_mean_c_mae_and_seed_paired_benefit(self) -> None:
        per_seed = {
            seed: _block(seed, 100.0, 90.0, [100.0, 100.0, 100.0], 9.9, 10.0)
            for seed in (0, 1, 2)
        }
        result = ab_claims.evaluate_claims(_inputs(per_seed))
        self.assertEqual(result["status"], "valid_gain")
        self.assertEqual(result["scope"], "overall")
        self.assertTrue(result["overall_gain"])
        self.assertTrue(result["formal_conclusion_allowed"])
        self.assertAlmostEqual(result["comparisons"]["C_reference"]["median_benefit"], 0.10)
        self.assertEqual(result["comparisons"]["A_reference"]["positive_seeds"], 3)
        self.assertTrue(result["rmse_constraint"]["passed"])
        self.assertFalse(result["conditional_only"])

        # C reference = arithmetic mean of the three C MAEs, not the MAE of a mean prediction.
        per_seed_mean = {
            seed: _block(seed, 100.0, 30.0, [10.0, 10.0, 100.0], 9.0, 10.0)
            for seed in (0, 1, 2)
        }
        mean_result = ab_claims.evaluate_claims(_inputs(per_seed_mean))
        row = mean_result["per_seed"][0]
        self.assertAlmostEqual(row["C_reference_MAE"], 40.0)  # (10+10+100)/3, not mean-prediction MAE
        self.assertAlmostEqual(row["C_benefit"], (40.0 - 30.0) / 40.0)

    def test_zero_denominator_is_non_assessable_and_seeds_are_not_dropped(self) -> None:
        per_seed = {
            seed: _block(seed, 0.0, 0.0, [100.0, 100.0, 100.0], 9.9, 10.0)
            for seed in (0, 1, 2)
        }
        result = ab_claims.evaluate_claims(_inputs(per_seed))
        self.assertFalse(result["overall_gain"])
        self.assertFalse(result["comparisons"]["A_reference"]["assessable"])
        self.assertEqual(result["comparisons"]["A_reference"]["n"], 3)
        self.assertEqual(result["comparisons"]["A_reference"]["assessed"], 0)
        self.assertEqual(result["status"], "non_assessable")
        self.assertTrue(result["formal_conclusion_allowed"])
        self.assertEqual(len(result["per_seed"]), 3)
        self.assertIsNone(result["per_seed"][0]["A_benefit"])

    def test_complete_negative_outcome_is_valid(self) -> None:
        per_seed = {
            seed: _block(seed, 100.0, 110.0, [100.0, 100.0, 100.0], 12.0, 10.0)
            for seed in (0, 1, 2)
        }
        result = ab_claims.evaluate_claims(_inputs(per_seed))
        self.assertEqual(result["status"], "valid_no_gain")
        self.assertTrue(result["formal_conclusion_allowed"])
        self.assertFalse(result["overall_gain"])
        self.assertEqual(result["scope"], "none")

    def test_rmse_constraint_blocks_overall_gain(self) -> None:
        per_seed = {
            seed: _block(seed, 100.0, 80.0, [100.0, 100.0, 100.0], 12.0, 10.0)
            for seed in (0, 1, 2)
        }
        result = ab_claims.evaluate_claims(_inputs(per_seed))
        self.assertTrue(result["comparisons"]["A_reference"]["passed"])
        self.assertTrue(result["comparisons"]["C_reference"]["passed"])
        self.assertFalse(result["rmse_constraint"]["passed"])
        self.assertFalse(result["overall_gain"])
        self.assertEqual(result["status"], "valid_no_gain")

    def test_group_only_claim_is_scoped_without_dropping_other_results(self) -> None:
        per_seed = {
            seed: _block(
                seed,
                100.0,
                99.5,
                [100.0, 100.0, 100.0],
                10.0,
                10.0,
                groups={"high": {"MAE": 80.0 if False else 100.0}},
            )
            for seed in (0, 1, 2)
        }
        # Replace group-specific A/B/C MAEs: only the "high" group passes.
        for seed in (0, 1, 2):
            block = per_seed[seed]
            block["A"]["groups"] = {"high": {"MAE": 100.0}}
            block["B"]["groups"] = {"high": {"MAE": 80.0}}
            for c in block["C"]:
                c["groups"] = {"high": {"MAE": 100.0}}
        result = ab_claims.evaluate_claims(_inputs(per_seed))
        self.assertFalse(result["overall_gain"])
        self.assertEqual(result["status"], "valid_group_only")
        self.assertEqual(result["scope"], "groups:high")
        self.assertEqual(result["group_claims"], ["high"])
        self.assertTrue(result["formal_conclusion_allowed"])
        self.assertFalse(result["group_results"]["low"]["passed"])

    def test_missing_seed_is_incomplete_not_negative(self) -> None:
        per_seed = {
            seed: _block(seed, 100.0, 90.0, [100.0, 100.0, 100.0], 9.9, 10.0)
            for seed in (0, 1)
        }
        result = ab_claims.evaluate_claims(_inputs(per_seed))
        self.assertEqual(result["status"], "incomplete")
        self.assertFalse(result["formal_conclusion_allowed"])
        self.assertFalse(result["overall_gain"])

    def test_environment_branch_confounding_is_detected(self) -> None:
        det = ab_claims.environment_confounding(
            {"a-s0-A": "cpu", "a-s1-A": "cpu", "a-s0-B": "cuda", "a-s1-B": "cuda",
             "a-s0-C0": "mps", "a-s0-C1": "mps"},
            {"a-s0-A": "A", "a-s1-A": "A", "a-s0-B": "B", "a-s1-B": "B",
             "a-s0-C0": "C", "a-s0-C1": "C"},
        )
        self.assertTrue(det["confounded"])
        self.assertIn("conditional", det["interpretation"])
        mixed = ab_claims.environment_confounding(
            {"a-s0-A": "cpu", "a-s0-B": "cpu", "a-s0-C0": "cuda"},
            {"a-s0-A": "A", "a-s0-B": "B", "a-s0-C0": "C"},
        )
        self.assertFalse(mixed["confounded"])
        per_seed = {
            seed: _block(seed, 100.0, 90.0, [100.0, 100.0, 100.0], 9.9, 10.0)
            for seed in (0, 1, 2)
        }
        result = ab_claims.evaluate_claims(
            _inputs(per_seed), environment_confounded=True
        )
        self.assertTrue(result["conditional_only"])
        self.assertFalse(result["attribution_allowed"])
        self.assertTrue(result["overall_gain"])


if __name__ == "__main__":
    unittest.main()
