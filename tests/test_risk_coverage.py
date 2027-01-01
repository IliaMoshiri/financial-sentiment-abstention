import unittest

import pandas as pd

from src.risk_coverage import calculate_risk_coverage
from src.abstention import apply_confidence_abstention
from src.selective_evaluation import evaluate_abstention


class TestRiskCoverage(unittest.TestCase):

    def setUp(self):
        self.predictions = pd.DataFrame({
            "sample_id": list(range(1, 11)),
            "confidence": [
                0.40, 0.45, 0.50, 0.55, 0.60,
                0.65, 0.70, 0.75, 0.80, 0.90
            ],
            "true_label": ["positive"] * 10,
            "predicted_label": (
                ["negative"] * 3 + ["positive"] * 7
            )
        })

        self.predictions["is_correct"] = (
            self.predictions["true_label"]
            == self.predictions["predicted_label"]
        )

    def test_number_of_points(self):
        result = calculate_risk_coverage(self.predictions)
        self.assertEqual(len(result), 6)

    def test_target_coverages(self):
        result = calculate_risk_coverage(self.predictions)

        self.assertEqual(
            result["target_coverage"].tolist(),
            [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        )

    def test_retained_counts(self):
        result = calculate_risk_coverage(self.predictions)

        self.assertEqual(
            result["retained_samples"].tolist(),
            [5, 6, 7, 8, 9, 10]
        )

    def test_full_coverage_error(self):
        result = calculate_risk_coverage(self.predictions)

        self.assertAlmostEqual(
            result.iloc[-1]["confidence_error_rate"],
            0.3
        )

    def test_primary_operating_point(self):
        result = calculate_risk_coverage(self.predictions)

        primary = result.loc[
            result["is_primary_operating_point"]
        ]

        self.assertEqual(len(primary), 1)

        self.assertAlmostEqual(
            primary.iloc[0]["confidence_error_rate"],
            1 / 8
        )

    def test_random_expectation(self):
        result = calculate_risk_coverage(self.predictions)

        for value in result["random_expected_error_rate"]:
            self.assertAlmostEqual(value, 0.3)

    def test_count_conservation(self):
        result = calculate_risk_coverage(self.predictions)

        self.assertTrue((
            result["retained_samples"]
            + result["abstained_samples"]
            == result["total_samples"]
        ).all())

    def test_actual_coverage(self):
        result = calculate_risk_coverage(
            self.predictions.iloc[:9]
        )

        primary = result.loc[
            result["is_primary_operating_point"]
        ].iloc[0]

        self.assertAlmostEqual(
            primary["actual_coverage"], 8 / 9
        )

    def test_input_order_independence(self):
        original = calculate_risk_coverage(self.predictions)

        shuffled = calculate_risk_coverage(
            self.predictions.sample(frac=1, random_state=42)
        )

        pd.testing.assert_frame_equal(original, shuffled)

    def test_tied_confidence(self):
        predictions = self.predictions.copy()
        predictions["confidence"] = 0.5

        result = calculate_risk_coverage(predictions)

        primary = result.loc[
            result["is_primary_operating_point"]
        ].iloc[0]

        self.assertAlmostEqual(
            primary["confidence_error_rate"], 1 / 8
        )

    def test_primary_matches_existing_policy(self):
        result = calculate_risk_coverage(self.predictions)

        primary = result.loc[
            result["is_primary_operating_point"]
        ].iloc[0]

        decisions = apply_confidence_abstention(
            self.predictions
        )

        expected = evaluate_abstention(decisions)

        self.assertAlmostEqual(
            primary["confidence_error_rate"],
            expected["selective_error_rate"]
        )

    def test_empty_predictions(self):
        with self.assertRaises(ValueError):
            calculate_risk_coverage(
                self.predictions.iloc[:0]
            )


if __name__ == "__main__":
    unittest.main()