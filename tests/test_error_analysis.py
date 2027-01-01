import unittest

import pandas as pd

from src.error_analysis import (
    extract_high_confidence_errors,
    create_review_template,
    summarize_error_analysis
)


class TestErrorAnalysis(unittest.TestCase):

    def setUp(self):
        self.decisions = pd.DataFrame({
            "sample_id": [4, 2, 1, 3, 5],
            "true_label": [
                "positive", "positive", "negative",
                "neutral", "positive"
            ],
            "predicted_label": [
                "neutral", "neutral", "neutral",
                "neutral", "negative"
            ],
            "prob_negative": [0.05, 0.1, 0.1, 0.1, 0.6],
            "prob_neutral": [0.9, 0.8, 0.8, 0.8, 0.3],
            "prob_positive": [0.05, 0.1, 0.1, 0.1, 0.1],
            "confidence": [0.9, 0.8, 0.8, 0.8, 0.6],
            "abstained": [False, False, False, False, True]
        })

        self.decisions["retained"] = (
            ~self.decisions["abstained"]
        )

        self.test_data = pd.DataFrame({
            "sample_id": [1, 2, 3, 4, 5],
            "sentence": [
                "Sentence one",
                "Sentence two",
                "Sentence three",
                "Sentence four",
                "Sentence five"
            ],
            "label": [
                "negative", "positive", "neutral",
                "positive", "positive"
            ]
        })

    def extract(self, limit=20):
        return extract_high_confidence_errors(
            self.decisions,
            self.test_data,
            limit
        )

    def test_only_incorrect_predictions(self):
        result = self.extract()

        self.assertTrue((
            result["true_label"]
            != result["predicted_label"]
        ).all())

    def test_confidence_order(self):
        result = self.extract()

        self.assertTrue(
            result["confidence"].is_monotonic_decreasing
        )

    def test_tie_breaking(self):
        result = self.extract()

        self.assertEqual(
            result["sample_id"].tolist(),
            [4, 1, 2, 5]
        )

    def test_limit(self):
        result = self.extract(limit=2)
        self.assertEqual(len(result), 2)

    def test_maximum_twenty_errors(self):
        decisions = pd.concat(
            [self.decisions] * 6,
            ignore_index=True
        )

        test_data = pd.concat(
            [self.test_data] * 6,
            ignore_index=True
        )

        decisions["sample_id"] = range(1, 31)

        test_data["sample_id"] = range(1, 31)

        test_data["label"] = decisions["true_label"].to_numpy()

        result = extract_high_confidence_errors(
            decisions, test_data
        )

        self.assertEqual(len(result), 20)

    def test_sentence_mapping(self):
        result = self.extract()

        self.assertEqual(
            result.iloc[0]["sentence"],
            "Sentence four"
        )

    def test_decision_mapping(self):
        result = self.extract()

        self.assertEqual(
            result.iloc[-1]["decision"],
            "abstained"
        )

    def test_duplicate_ids(self):
        self.test_data.loc[1, "sample_id"] = 1

        with self.assertRaises(ValueError):
            self.extract()

    def test_missing_ids(self):
        self.test_data = self.test_data.iloc[:-1]

        with self.assertRaises(ValueError):
            self.extract()

    def test_label_mismatch(self):
        self.test_data.loc[0, "label"] = "positive"

        with self.assertRaises(ValueError):
            self.extract()

    def test_review_template(self):
        review = create_review_template(self.extract())

        self.assertTrue(
            review["primary_category"].eq("").all()
        )

        self.assertTrue(
            review["review_status"].eq("pending").all()
        )

    def test_no_verified_findings_before_review(self):
        report = summarize_error_analysis(
            self.decisions,
            self.extract()
        )

        self.assertEqual(
            report["verified_qualitative_findings"], []
        )

        self.assertEqual(
            report["human_review_status"], "pending"
        )

    def test_no_errors(self):
        self.decisions["predicted_label"] = (
            self.decisions["true_label"]
        )

        self.assertTrue(self.extract().empty)


if __name__ == "__main__":
    unittest.main()