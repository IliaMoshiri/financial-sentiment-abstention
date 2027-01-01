import unittest

import pandas as pd

from src.selective_evaluation import evaluate_abstention


class TestSelectiveEvaluation(unittest.TestCase):

    def setUp(self):
        self.decisions = pd.DataFrame({
            "sample_id": [1, 2, 3, 4, 5],
            "true_label": [
                "negative",
                "negative",
                "neutral",
                "positive",
                "positive"
            ],
            "predicted_label": [
                "neutral",
                "negative",
                "neutral",
                "neutral",
                "positive"
            ],
            "abstained": [
                True, False, False, False, False
            ],
            "retained": [
                False, True, True, True, True
            ]
        })

    def test_full_coverage_error(self):
        report = evaluate_abstention(self.decisions)

        self.assertAlmostEqual(
            report["full_coverage_error_rate"], 0.4
        )

    def test_selective_error(self):
        report = evaluate_abstention(self.decisions)

        self.assertAlmostEqual(
            report["selective_error_rate"], 0.25
        )

    def test_actual_coverage(self):
        report = evaluate_abstention(self.decisions)

        self.assertAlmostEqual(
            report["actual_coverage"], 0.8
        )

    def test_absolute_error_reduction(self):
        report = evaluate_abstention(self.decisions)

        self.assertAlmostEqual(
            report["absolute_error_reduction"], 0.15
        )

        self.assertAlmostEqual(
            report["absolute_error_reduction_pp"], 15.0
        )

    def test_relative_error_reduction(self):
        report = evaluate_abstention(self.decisions)

        self.assertAlmostEqual(
            report["relative_error_reduction"], 0.375
        )

    def test_fraction_of_errors_referred(self):
        report = evaluate_abstention(self.decisions)

        self.assertAlmostEqual(
            report["fraction_of_errors_referred"], 0.5
        )

    def test_class_coverage(self):
        report = evaluate_abstention(self.decisions)

        coverage = report["class_coverage"]

        self.assertAlmostEqual(
            coverage["negative"]["coverage"], 0.5
        )

        self.assertAlmostEqual(
            coverage["neutral"]["coverage"], 1.0
        )

        self.assertAlmostEqual(
            coverage["positive"]["coverage"], 1.0
        )

    def test_prediction_accounting(self):
        report = evaluate_abstention(self.decisions)

        full = report["full_summary"]
        retained = report["retained_summary"]
        abstained = report["abstained_summary"]

        for key in [
            "total_samples",
            "correct_predictions",
            "incorrect_predictions"
        ]:
            self.assertEqual(
                full[key],
                retained[key] + abstained[key]
            )

    def test_zero_baseline_error(self):
        perfect = self.decisions.copy()

        perfect["predicted_label"] = perfect["true_label"]

        report = evaluate_abstention(perfect)

        self.assertEqual(
            report["full_coverage_error_rate"], 0.0
        )

        self.assertIsNone(
            report["relative_error_reduction"]
        )

        self.assertIsNone(
            report["fraction_of_errors_referred"]
        )

    def test_negative_error_reduction(self):
        worse = self.decisions.copy()

        worse["abstained"] = [
            False, True, False, False, False
        ]

        worse["retained"] = ~worse["abstained"]

        report = evaluate_abstention(worse)

        self.assertAlmostEqual(
            report["absolute_error_reduction"], -0.1
        )

    def test_inconsistent_decisions(self):
        invalid = self.decisions.copy()

        invalid.loc[0, "retained"] = True

        with self.assertRaises(ValueError):
            evaluate_abstention(invalid)

    def test_no_retained_samples(self):
        invalid = self.decisions.copy()

        invalid["abstained"] = True
        invalid["retained"] = False

        with self.assertRaises(ValueError):
            evaluate_abstention(invalid)

    def test_zero_abstention(self):
        decisions = self.decisions.copy()

        decisions["abstained"] = False
        decisions["retained"] = True

        report = evaluate_abstention(decisions)

        self.assertAlmostEqual(
            report["actual_coverage"], 1.0
        )

        self.assertAlmostEqual(
            report["absolute_error_reduction"], 0.0
        )

        self.assertIsNone(
            report["abstained_summary"]["error_rate"]
        )


if __name__ == "__main__":
    unittest.main()