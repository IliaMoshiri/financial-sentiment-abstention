import unittest

import pandas as pd

from src.abstention import (
    get_abstention_count,
    select_low_confidence_samples,
    apply_confidence_abstention
)


class TestAbstention(unittest.TestCase):

    def setUp(self):
        self.predictions = pd.DataFrame({
            "sample_id": [5, 3, 1, 4, 2],
            "confidence": [0.9, 0.4, 0.8, 0.7, 0.4],
            "true_label": [
                "positive",
                "negative",
                "neutral",
                "positive",
                "negative"
            ],
            "predicted_label": [
                "positive",
                "neutral",
                "neutral",
                "positive",
                "negative"
            ]
        })

    def test_abstention_count(self):
        self.assertEqual(get_abstention_count(967), 193)
        self.assertEqual(get_abstention_count(968), 193)
        self.assertEqual(get_abstention_count(9), 1)

    def test_lowest_confidence_selection(self):
        selected = select_low_confidence_samples(
            self.predictions,
            rate=0.4
        )

        self.assertEqual(selected, [2, 3])

    def test_tie_breaking(self):
        selected = select_low_confidence_samples(
            self.predictions
        )

        self.assertEqual(selected, [2])

    def test_selection_without_labels(self):
        candidates = self.predictions[
            ["sample_id", "confidence"]
        ]

        selected = select_low_confidence_samples(
            candidates
        )

        self.assertEqual(selected, [2])

    def test_label_independence(self):
        modified = self.predictions.copy()

        modified["true_label"] = "positive"
        modified["predicted_label"] = "negative"

        original = select_low_confidence_samples(
            self.predictions
        )

        changed = select_low_confidence_samples(
            modified
        )

        self.assertEqual(original, changed)

    def test_input_order_independence(self):
        shuffled = self.predictions.sample(
            frac=1,
            random_state=7
        )

        first = select_low_confidence_samples(
            self.predictions
        )

        second = select_low_confidence_samples(
            shuffled
        )

        self.assertEqual(first, second)

    def test_decision_counts(self):
        decisions = apply_confidence_abstention(
            self.predictions
        )

        self.assertEqual(
            int(decisions["abstained"].sum()), 1
        )

        self.assertEqual(
            int(decisions["retained"].sum()), 4
        )

        self.assertEqual(len(decisions), 5)

    def test_original_predictions_unchanged(self):
        original = self.predictions.copy(deep=True)

        apply_confidence_abstention(self.predictions)

        pd.testing.assert_frame_equal(
            self.predictions,
            original
        )

    def test_zero_abstention(self):
        decisions = apply_confidence_abstention(
            self.predictions,
            rate=0
        )

        self.assertEqual(
            int(decisions["abstained"].sum()), 0
        )

        self.assertTrue(decisions["retained"].all())

    def test_invalid_rate(self):
        for rate in [-0.1, 1.0, 1.2]:
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    get_abstention_count(10, rate)

    def test_invalid_confidence(self):
        for value in [-0.1, 1.1, float("nan")]:
            with self.subTest(value=value):
                invalid = self.predictions.copy()

                invalid.loc[0, "confidence"] = value

                with self.assertRaises(ValueError):
                    select_low_confidence_samples(invalid)

    def test_duplicate_sample_ids(self):
        invalid = self.predictions.copy()

        invalid.loc[0, "sample_id"] = 3

        with self.assertRaises(ValueError):
            select_low_confidence_samples(invalid)


if __name__ == "__main__":
    unittest.main()