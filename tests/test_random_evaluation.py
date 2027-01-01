import unittest

import pandas as pd

from src.abstention import apply_confidence_abstention
from src.selective_evaluation import evaluate_abstention
from src.random_evaluation import (
    summarize_values,
    run_random_repetitions,
    build_random_report
)


class TestRandomEvaluation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.predictions = pd.DataFrame({
            "sample_id": list(range(1, 11)),
            "confidence": [
                0.9, 0.4, 0.8, 0.5, 0.7,
                0.6, 0.9, 0.8, 0.5, 0.7
            ],
            "true_label": [
                "positive", "negative", "neutral",
                "positive", "negative", "neutral",
                "positive", "negative", "neutral",
                "positive"
            ],
            "predicted_label": [
                "positive", "neutral", "neutral",
                "negative", "negative", "neutral",
                "positive", "negative", "positive",
                "positive"
            ]
        })

        confidence_decisions = (
            apply_confidence_abstention(
                cls.predictions
            )
        )

        cls.confidence_metrics = evaluate_abstention(
            confidence_decisions
        )

        cls.runs, cls.selections = (
            run_random_repetitions(
                cls.predictions,
                repetitions=100,
                master_seed=42
            )
        )

    def test_repetition_count(self):
        self.assertEqual(len(self.runs), 100)

        self.assertEqual(
            self.runs["run"].tolist(),
            list(range(1, 101))
        )

    def test_equal_coverage(self):
        self.assertTrue(
            (self.runs["retained_samples"] == 8).all()
        )

        self.assertTrue(
            (self.runs["abstained_samples"] == 2).all()
        )

    def test_selection_records(self):
        self.assertEqual(len(self.selections), 200)

        counts = self.selections.groupby(
            "run"
        ).size()

        self.assertTrue((counts == 2).all())

    def test_no_duplicate_selections(self):
        self.assertFalse(
            self.selections.duplicated(
                subset=["run", "sample_id"]
            ).any()
        )

    def test_reproducible_experiments(self):
        first_runs, first_ids = run_random_repetitions(
            self.predictions,
            repetitions=5,
            master_seed=42
        )

        second_runs, second_ids = run_random_repetitions(
            self.predictions,
            repetitions=5,
            master_seed=42
        )

        pd.testing.assert_frame_equal(
            first_runs, second_runs
        )

        pd.testing.assert_frame_equal(
            first_ids, second_ids
        )

    def test_error_accounting(self):
        total_errors = 3

        accounted = (
            self.runs["retained_errors"]
            + self.runs["referred_errors"]
        )

        self.assertTrue(
            (accounted == total_errors).all()
        )

    def test_statistics(self):
        stats = summarize_values(
            [0.1, 0.2, 0.3]
        )

        self.assertAlmostEqual(stats["mean"], 0.2)
        self.assertAlmostEqual(stats["std"], 0.1)
        self.assertAlmostEqual(stats["min"], 0.1)
        self.assertAlmostEqual(stats["max"], 0.3)

        self.assertAlmostEqual(
            stats["percentile_2_5"], 0.105
        )

        self.assertAlmostEqual(
            stats["percentile_97_5"], 0.295
        )

    def test_single_value_statistics(self):
        stats = summarize_values([0.2])

        self.assertAlmostEqual(stats["mean"], 0.2)
        self.assertIsNone(stats["std"])

    def test_empty_statistics(self):
        with self.assertRaises(ValueError):
            summarize_values([])

    def test_theoretical_expectation(self):
        report = build_random_report(
            self.runs,
            self.confidence_metrics
        )

        theory = report["theoretical_expectation"]

        self.assertAlmostEqual(
            theory["selective_error_rate"],
            0.3
        )

        self.assertAlmostEqual(
            theory["referred_errors"],
            0.6
        )

    def test_policy_comparison(self):
        report = build_random_report(
            self.runs,
            self.confidence_metrics
        )

        expected = (
            self.runs["selective_error_rate"].mean()
            - self.confidence_metrics[
                "selective_error_rate"
            ]
        ) * 100

        self.assertAlmostEqual(
            report["comparison"][
                "random_minus_confidence_pp"
            ],
            expected
        )

    def test_comparison_accounting(self):
        report = build_random_report(
            self.runs,
            self.confidence_metrics
        )

        comparison = report["comparison"]

        count = (
            comparison["random_runs_better_than_confidence"]
            + comparison["random_runs_equal_to_confidence"]
            + comparison["random_runs_worse_than_confidence"]
        )

        self.assertEqual(count, 100)

    def test_different_coverage_rejected(self):
        invalid = self.confidence_metrics.copy()

        invalid["retained_samples"] = 7

        with self.assertRaises(ValueError):
            build_random_report(
                self.runs, invalid
            )

    def test_class_coverage_statistics(self):
        report = build_random_report(
            self.runs,
            self.confidence_metrics
        )

        for label in ["negative", "neutral", "positive"]:
            stats = report[
                "class_coverage_statistics"
            ][label]

            self.assertGreaterEqual(stats["mean"], 0)
            self.assertLessEqual(stats["mean"], 1)


if __name__ == "__main__":
    unittest.main()