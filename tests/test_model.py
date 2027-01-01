import unittest

import numpy as np
import pandas as pd

import json

from src.experiment import serialize_parameters

from src.model import (
    build_pipeline,
    train_model,
    generate_predictions
)


class TestModel(unittest.TestCase):

    def setUp(self):
        self.train_data = pd.DataFrame({
            "sample_id": [1, 2, 3, 4, 5, 6],
            "sentence": [
                "Revenue increased significantly",
                "Strong growth in profits",
                "Revenue decreased significantly",
                "Company reported major losses",
                "Annual report published",
                "Board meeting scheduled"
            ],
            "label": [
                "positive", "positive",
                "negative", "negative",
                "neutral", "neutral"
            ]
        })

        self.validation_data = pd.DataFrame({
            "sample_id": [7, 8, 9],
            "sentence": [
                "Profits increased",
                "Revenue decreased",
                "Report published validationonlyword"
            ],
            "label": [
                "positive",
                "negative",
                "neutral"
            ]
        })

        self.pipeline = train_model(self.train_data)

    def test_pipeline_configuration(self):
        pipeline = build_pipeline()

        vectorizer = pipeline.named_steps["tfidf"]
        classifier = pipeline.named_steps["classifier"]

        self.assertEqual(vectorizer.ngram_range, (1, 2))
        self.assertTrue(vectorizer.lowercase)
        self.assertEqual(vectorizer.norm, "l2")
        self.assertTrue(vectorizer.use_idf)
        self.assertTrue(vectorizer.smooth_idf)
        self.assertFalse(vectorizer.sublinear_tf)

        params = classifier.get_params()
        if "alpha" in params:
            self.assertEqual(params["alpha"], 1.0)
        else:
            self.assertEqual(params["C"], 1.0)

        self.assertEqual(classifier.max_iter, 2000)
        self.assertEqual(classifier.solver, "lbfgs")
        self.assertIsNone(classifier.class_weight)

        params = classifier.get_params()

        if params.get("penalty") == "l2":
            self.assertEqual(params["penalty"], "l2")
        else:
            self.assertEqual(params.get("l1_ratio"), 0.0)

    def test_prediction_count(self):
        predictions = generate_predictions(
            self.pipeline,
            self.validation_data
        )

        self.assertEqual(len(predictions), 3)

    def test_valid_prediction_labels(self):
        predictions = generate_predictions(
            self.pipeline,
            self.validation_data
        )

        valid_labels = {
            "positive", "negative", "neutral"
        }

        self.assertTrue(
            set(predictions["predicted_label"])
            .issubset(valid_labels)
        )

    def test_probability_range(self):
        probabilities = self.pipeline.predict_proba(
            self.validation_data["sentence"]
        )

        self.assertTrue(
            np.all(probabilities >= 0)
        )

        self.assertTrue(
            np.all(probabilities <= 1)
        )

    def test_probability_sum(self):
        probabilities = self.pipeline.predict_proba(
            self.validation_data["sentence"]
        )

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            np.ones(len(self.validation_data)),
            atol=1e-8
        )

    def test_confidence_calculation(self):
        predictions = generate_predictions(
            self.pipeline,
            self.validation_data
        )

        probability_columns = [
            "prob_negative",
            "prob_neutral",
            "prob_positive"
        ]

        expected = predictions[
            probability_columns
        ].max(axis=1)

        np.testing.assert_allclose(
            predictions["confidence"],
            expected
        )

    def test_prediction_matches_max_probability(self):
        predictions = generate_predictions(
            self.pipeline,
            self.validation_data
        )

        expected = self.pipeline.predict(
            self.validation_data["sentence"]
        )

        np.testing.assert_array_equal(
            predictions["predicted_label"],
            expected
        )

    def test_preserve_sample_ids(self):
        predictions = generate_predictions(
            self.pipeline,
            self.validation_data
        )

        self.assertEqual(
            predictions["sample_id"].tolist(),
            [7, 8, 9]
        )

    def test_no_vocabulary_leakage(self):
        vectorizer = self.pipeline.named_steps["tfidf"]

        self.assertNotIn(
            "validationonlyword",
            vectorizer.vocabulary_
        )

    def test_prediction_does_not_refit_vectorizer(self):
        vectorizer = self.pipeline.named_steps["tfidf"]

        original_vocabulary = vectorizer.vocabulary_.copy()
        original_idf = vectorizer.idf_.copy()

        generate_predictions(
            self.pipeline,
            self.validation_data
        )

        self.assertEqual(
            vectorizer.vocabulary_,
            original_vocabulary
        )

        np.testing.assert_array_equal(
            vectorizer.idf_,
            original_idf
        )

    def test_reproducible_predictions(self):
        second_pipeline = train_model(self.train_data)

        first = self.pipeline.predict_proba(
            self.validation_data["sentence"]
        )

        second = second_pipeline.predict_proba(
            self.validation_data["sentence"]
        )

        np.testing.assert_allclose(
            first,
            second,
            atol=1e-8
        )

    def test_parameter_serialization(self):
        for estimator in self.pipeline.named_steps.values():
            params = serialize_parameters(
                estimator.get_params()
            )

            json.dumps(params, allow_nan=False)


if __name__ == "__main__":
    unittest.main()