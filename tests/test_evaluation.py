import unittest

import pandas as pd

from src.evaluation import evaluate_predictions


class TestEvaluation(unittest.TestCase):

    def setUp(self):
        self.predictions = pd.DataFrame({
            "true_label": [
                "negative",
                "neutral",
                "positive",
                "positive"
            ],
            "predicted_label": [
                "negative",
                "neutral",
                "neutral",
                "positive"
            ]
        })

    def test_accuracy(self):
        metrics = evaluate_predictions(
            self.predictions
        )

        self.assertAlmostEqual(
            metrics["accuracy"], 0.75
        )

    def test_error_rate(self):
        metrics = evaluate_predictions(
            self.predictions
        )

        self.assertAlmostEqual(
            metrics["error_rate"], 0.25
        )

    def test_prediction_counts(self):
        metrics = evaluate_predictions(
            self.predictions
        )

        self.assertEqual(
            metrics["total_samples"], 4
        )

        self.assertEqual(
            metrics["correct_predictions"], 3
        )

        self.assertEqual(
            metrics["incorrect_predictions"], 1
        )

    def test_confusion_matrix(self):
        metrics = evaluate_predictions(
            self.predictions
        )

        expected = [
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 1]
        ]

        self.assertEqual(
            metrics["confusion_matrix"]["matrix"],
            expected
        )

    def test_macro_f1(self):
        metrics = evaluate_predictions(
            self.predictions
        )

        expected = (1 + 2/3 + 2/3) / 3

        self.assertAlmostEqual(
            metrics["macro_f1"],
            expected
        )

    def test_empty_predictions(self):
        empty = self.predictions.iloc[0:0]

        with self.assertRaises(ValueError):
            evaluate_predictions(empty)


if __name__ == "__main__":
    unittest.main()