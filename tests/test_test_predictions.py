import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.test_predictions import generate_test_predictions


class TestTestPredictions(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "sample_id": [2, 1, 3],
            "sentence": [
                "Company reports a loss",
                "Revenue increased",
                "Meeting scheduled"
            ],
            "label": [
                "negative", "positive", "neutral"
            ]
        })

        self.model = Mock()

        self.model.classes_ = np.array([
            "negative", "neutral", "positive"
        ])

        self.model.predict_proba.return_value = np.array([
            [0.1, 0.2, 0.7],
            [0.8, 0.1, 0.1],
            [0.2, 0.6, 0.2]
        ])

        self.model.predict.return_value = np.array([
            "positive", "negative", "neutral"
        ])

    def test_prediction_count(self):
        result = generate_test_predictions(
            self.model, self.data
        )

        self.assertEqual(len(result), 3)

    def test_stable_sample_order(self):
        result = generate_test_predictions(
            self.model, self.data
        )

        self.assertEqual(
            result["sample_id"].tolist(),
            [1, 2, 3]
        )

    def test_confidence_calculation(self):
        result = generate_test_predictions(
            self.model, self.data
        )

        np.testing.assert_allclose(
            result["confidence"],
            [0.7, 0.8, 0.6]
        )

    def test_probability_mapping(self):
        result = generate_test_predictions(
            self.model, self.data
        )

        self.assertAlmostEqual(
            result.loc[0, "prob_positive"], 0.7
        )

        self.assertAlmostEqual(
            result.loc[1, "prob_negative"], 0.8
        )

    def test_no_model_training(self):
        generate_test_predictions(
            self.model, self.data
        )

        self.model.fit.assert_not_called()
        self.model.fit_transform.assert_not_called()
        self.model.partial_fit.assert_not_called()

    def test_only_text_passed_to_model(self):
        generate_test_predictions(
            self.model, self.data
        )

        expected = self.data.sort_values(
            "sample_id"
        )["sentence"].tolist()

        args = self.model.predict.call_args.args

        self.assertEqual(len(args), 1)
        self.assertEqual(args[0].tolist(), expected)

        args = self.model.predict_proba.call_args.args

        self.assertEqual(len(args), 1)
        self.assertEqual(args[0].tolist(), expected)

    def test_correctness_flags(self):
        result = generate_test_predictions(
            self.model, self.data
        )

        self.assertTrue(result["is_correct"].all())

    def test_invalid_probability_sum(self):
        self.model.predict_proba.return_value[0] = [
            0.2, 0.2, 0.2
        ]

        with self.assertRaises(AssertionError):
            generate_test_predictions(
                self.model, self.data
            )

    def test_duplicate_sample_ids(self):
        invalid = self.data.copy()

        invalid.loc[1, "sample_id"] = 2

        with self.assertRaises(ValueError):
            generate_test_predictions(
                self.model, invalid
            )

    def test_prediction_probability_mismatch(self):
        self.model.predict.return_value[0] = "negative"

        with self.assertRaises(AssertionError):
            generate_test_predictions(
                self.model, self.data
            )


if __name__ == "__main__":
    unittest.main()