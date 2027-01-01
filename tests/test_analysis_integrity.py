import unittest

import pandas as pd

from src.analysis_integrity import compare_reports
from src.analysis_experiment import validate_risk_coverage


class TestAnalysisIntegrity(unittest.TestCase):

    def test_matching_reports(self):
        actual = {
            "accuracy": 0.8,
            "counts": [10, 20]
        }

        compare_reports(actual, actual)

    def test_numeric_mismatch(self):
        with self.assertRaises(ValueError):
            compare_reports(
                {"error": 0.2},
                {"error": 0.3}
            )

    def test_count_mismatch(self):
        with self.assertRaises(ValueError):
            compare_reports(
                {"samples": 100},
                {"samples": 99}
            )

    def test_list_mismatch(self):
        with self.assertRaises(ValueError):
            compare_reports([1, 2], [1, 2, 3])

    def test_float_tolerance(self):
        compare_reports(
            {"error": 0.2},
            {"error": 0.20000000000001}
        )

    def create_risk_data(self):
        risk = pd.DataFrame({
            "target_coverage": [0.8, 1.0],
            "actual_coverage": [0.8, 1.0],
            "confidence_error_rate": [0.125, 0.2],
            "retained_samples": [80, 100],
            "abstained_samples": [20, 0],
            "total_samples": [100, 100],
            "is_primary_operating_point": [True, False]
        })

        data = {
            "confidence": {
                "actual_coverage": 0.8,
                "selective_error_rate": 0.125,
                "retained_samples": 80
            },
            "full": {"error_rate": 0.2}
        }

        return risk, data

    def test_valid_risk_results(self):
        risk, data = self.create_risk_data()
        validate_risk_coverage(risk, data)

    def test_primary_error_mismatch(self):
        risk, data = self.create_risk_data()

        risk.loc[0, "confidence_error_rate"] = 0.15

        with self.assertRaises(AssertionError):
            validate_risk_coverage(risk, data)

    def test_full_error_mismatch(self):
        risk, data = self.create_risk_data()

        risk.loc[1, "confidence_error_rate"] = 0.3

        with self.assertRaises(AssertionError):
            validate_risk_coverage(risk, data)

    def test_invalid_sample_counts(self):
        risk, data = self.create_risk_data()

        risk.loc[0, "abstained_samples"] = 19

        with self.assertRaises(ValueError):
            validate_risk_coverage(risk, data)


if __name__ == "__main__":
    unittest.main()