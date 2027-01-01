import unittest
from math import comb

from src.statistical_analysis import (
    exact_hypergeometric_test,
    build_statistical_report
)


class TestStatisticalAnalysis(unittest.TestCase):

    def test_known_probability(self):
        report = exact_hypergeometric_test(
            10, 3, 4, 0
        )

        expected = comb(7, 4) / comb(10, 4)

        self.assertAlmostEqual(
            report["p_value"], expected
        )

    def test_cumulative_probability(self):
        report = exact_hypergeometric_test(
            10, 3, 4, 1
        )

        expected = (
            comb(3, 0) * comb(7, 4)
            + comb(3, 1) * comb(7, 3)
        ) / comb(10, 4)

        self.assertAlmostEqual(
            report["p_value"], expected
        )

    def test_expected_errors(self):
        report = exact_hypergeometric_test(
            100, 20, 80, 12
        )

        self.assertAlmostEqual(
            report["expected_retained_errors"], 16
        )

    def test_probability_range(self):
        report = exact_hypergeometric_test(
            100, 20, 80, 12
        )

        self.assertGreaterEqual(report["p_value"], 0)
        self.assertLessEqual(report["p_value"], 1)

    def test_monotonic_probability(self):
        first = exact_hypergeometric_test(
            100, 20, 80, 10
        )

        second = exact_hypergeometric_test(
            100, 20, 80, 15
        )

        self.assertLess(
            first["p_value"],
            second["p_value"]
        )

    def test_no_errors(self):
        report = exact_hypergeometric_test(
            100, 0, 80, 0
        )

        self.assertEqual(report["p_value"], 1.0)

    def test_all_predictions_wrong(self):
        report = exact_hypergeometric_test(
            100, 100, 80, 80
        )

        self.assertEqual(report["p_value"], 1.0)

    def test_full_coverage(self):
        report = exact_hypergeometric_test(
            100, 20, 100, 20
        )

        self.assertEqual(report["p_value"], 1.0)

    def test_invalid_population(self):
        with self.assertRaises(ValueError):
            exact_hypergeometric_test(0, 0, 0, 0)

    def test_invalid_error_count(self):
        with self.assertRaises(ValueError):
            exact_hypergeometric_test(10, 11, 8, 5)

    def test_impossible_observation(self):
        with self.assertRaises(ValueError):
            exact_hypergeometric_test(10, 8, 9, 0)

    def test_non_integer_counts(self):
        with self.assertRaises(ValueError):
            exact_hypergeometric_test(10, 3, 4, 0.5)

    def create_metrics(self):
        confidence = {
            "total_samples": 100,
            "retained_samples": 80,
            "abstained_samples": 20,
            "full_coverage_error_rate": 0.2,
            "selective_error_rate": 0.125,
            "full_summary": {
                "incorrect_predictions": 20
            },
            "retained_summary": {
                "incorrect_predictions": 10
            }
        }

        random = {
            "total_samples": 100,
            "retained_samples": 80,
            "abstained_samples": 20,
            "full_coverage_error_rate": 0.2,
            "selective_error_rate_statistics": {
                "mean": 0.2
            }
        }

        return confidence, random

    def test_effect_size(self):
        confidence, random = self.create_metrics()

        report = build_statistical_report(
            confidence, random
        )

        self.assertAlmostEqual(
            report["primary_effect"]["difference_pp"],
            7.5
        )

    def test_relative_effect(self):
        confidence, random = self.create_metrics()

        report = build_statistical_report(
            confidence, random
        )

        self.assertAlmostEqual(
            report["primary_effect"][
                "relative_reduction_vs_random"
            ],
            0.375
        )

    def test_different_coverage(self):
        confidence, random = self.create_metrics()

        random["retained_samples"] = 79

        with self.assertRaises(ValueError):
            build_statistical_report(
                confidence, random
            )

    def test_unfavorable_result_preserved(self):
        confidence, random = self.create_metrics()

        random["selective_error_rate_statistics"]["mean"] = 0.1

        report = build_statistical_report(
            confidence, random
        )

        self.assertLess(
            report["primary_effect"]["difference_pp"],
            0
        )


if __name__ == "__main__":
    unittest.main()