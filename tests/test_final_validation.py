import unittest

import pandas as pd

from src.final_validation import (
    independent_hypergeometric,
    verify_review_file,
    compare_frames,
    run_check,
    ValidationWarning
)


class TestIndependentStatistics(unittest.TestCase):

    def test_known_probability(self):
        result = independent_hypergeometric(
            10, 4, 5, 0
        )

        self.assertAlmostEqual(result, 1 / 42)

    def test_cumulative_probability(self):
        result = independent_hypergeometric(
            10, 4, 5, 1
        )

        self.assertAlmostEqual(result, 11 / 42)

    def test_no_population_errors(self):
        result = independent_hypergeometric(
            10, 0, 5, 0
        )

        self.assertEqual(result, 1.0)

    def test_full_coverage(self):
        result = independent_hypergeometric(
            10, 4, 10, 4
        )

        self.assertEqual(result, 1.0)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            independent_hypergeometric(
                10, 11, 5, 2
            )

    def test_impossible_observation(self):
        with self.assertRaises(ValueError):
            independent_hypergeometric(
                10, 4, 9, 0
            )

    def test_probability_monotonicity(self):
        first = independent_hypergeometric(
            10, 4, 5, 1
        )

        second = independent_hypergeometric(
            10, 4, 5, 2
        )

        self.assertLess(first, second)


class TestReviewValidation(unittest.TestCase):

    def setUp(self):
        self.errors = pd.DataFrame({
            "rank": [1, 2],
            "sample_id": [10, 20],
            "sentence": ["Example one", "Example two"],
            "true_label": ["positive", "negative"],
            "predicted_label": ["neutral", "neutral"],
            "confidence": [0.85, 0.8]
        })

        self.review = self.errors.copy()

        self.review["primary_category"] = [
            "semantic_ambiguity",
            "financial_terminology"
        ]

        self.review["secondary_category"] = [
            "", "context_dependency"
        ]

        self.review["evidence_from_text"] = [
            "Example one",
            "Example two"
        ]

        self.review["researcher_explanation"] = [
            "Possible ambiguity.",
            "Possible domain-specific meaning."
        ]

        self.review["review_certainty"] = [
            "medium", "low"
        ]

        self.review["review_status"] = "completed"

    def test_valid_review(self):
        result = verify_review_file(
            self.review,
            self.errors
        )

        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["pending"], 0)

    def test_pending_review(self):
        self.review.loc[0, "review_status"] = (
            "ai_draft_pending_human_review"
        )

        result = verify_review_file(
            self.review,
            self.errors
        )

        self.assertEqual(result["pending"], 1)

    def test_invalid_category(self):
        self.review.loc[0, "primary_category"] = "invalid"

        with self.assertRaises(ValueError):
            verify_review_file(
                self.review,
                self.errors
            )

    def test_missing_explanation(self):
        self.review.loc[0, "researcher_explanation"] = ""

        with self.assertRaises(ValueError):
            verify_review_file(
                self.review,
                self.errors
            )

    def test_changed_original_label(self):
        self.review.loc[0, "true_label"] = "negative"

        with self.assertRaises(AssertionError):
            verify_review_file(
                self.review,
                self.errors
            )

    def test_changed_confidence(self):
        self.review.loc[0, "confidence"] = 0.99

        with self.assertRaises(AssertionError):
            verify_review_file(
                self.review,
                self.errors
            )

    def test_duplicate_review_ids(self):
        self.review.loc[1, "sample_id"] = 10

        with self.assertRaises(ValueError):
            verify_review_file(
                self.review,
                self.errors
            )

    def test_missing_review_sample(self):
        with self.assertRaises(AssertionError):
            verify_review_file(
                self.review.iloc[:1],
                self.errors
            )

    def test_invalid_review_status(self):
        self.review.loc[0, "review_status"] = "unknown"

        with self.assertRaises(ValueError):
            verify_review_file(
                self.review,
                self.errors
            )


class TestValidationReporting(unittest.TestCase):

    def test_passed_check(self):
        checks = {}

        run_check(
            "example",
            lambda: {"valid": True},
            checks
        )

        self.assertEqual(
            checks["example"]["status"],
            "passed"
        )

    def test_failed_check(self):
        checks = {}

        def invalid():
            raise ValueError("Invalid input")

        run_check("example", invalid, checks)

        self.assertEqual(
            checks["example"]["status"],
            "failed"
        )

    def test_warning_check(self):
        checks = {}

        def warning():
            raise ValidationWarning("Manual review required")

        run_check("example", warning, checks)

        self.assertEqual(
            checks["example"]["status"],
            "warning"
        )

    def test_frame_numeric_tolerance(self):
        first = pd.DataFrame({
            "value": [0.2]
        })

        second = pd.DataFrame({
            "value": [0.20000000000001]
        })

        compare_frames(first, second)


if __name__ == "__main__":
    unittest.main()