import unittest

import pandas as pd

from src.test_integrity import validate_assignment_ids
from src.abstention import apply_confidence_abstention
from src.selective_evaluation import evaluate_abstention
from src.random_evaluation import run_random_repetitions
from src.final_experiment import validate_final_results


class TestFinalIntegrity(unittest.TestCase):

    def setUp(self):
        self.splits = {
            "train": pd.DataFrame({
                "sample_id": [1, 2, 3]
            }),
            "validation": pd.DataFrame({
                "sample_id": [4]
            }),
            "test": pd.DataFrame({
                "sample_id": [5, 6]
            })
        }

        self.assignments = pd.DataFrame({
            "sample_id": [1, 2, 3, 4, 5, 6],
            "split": [
                "train", "train", "train",
                "validation", "test", "test"
            ]
        })

    def test_valid_assignments(self):
        validate_assignment_ids(
            self.splits, self.assignments
        )

    def test_overlapping_ids(self):
        self.splits["test"].loc[0, "sample_id"] = 1

        with self.assertRaises(ValueError):
            validate_assignment_ids(
                self.splits, self.assignments
            )

    def test_missing_sample(self):
        self.splits["test"] = self.splits["test"].iloc[:1]

        with self.assertRaises(AssertionError):
            validate_assignment_ids(
                self.splits, self.assignments
            )

    def test_wrong_split_assignment(self):
        self.assignments.loc[0, "split"] = "test"

        with self.assertRaises(AssertionError):
            validate_assignment_ids(
                self.splits, self.assignments
            )

    def test_duplicate_ids(self):
        self.splits["test"].loc[1, "sample_id"] = 5

        with self.assertRaises(ValueError):
            validate_assignment_ids(
                self.splits, self.assignments
            )


class TestFinalConsistency(unittest.TestCase):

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

        cls.predictions["is_correct"] = (
            cls.predictions["true_label"]
            == cls.predictions["predicted_label"]
        )

        cls.decisions = apply_confidence_abstention(
            cls.predictions
        )

        cls.metrics = evaluate_abstention(
            cls.decisions
        )

        cls.runs, cls.selections = (
            run_random_repetitions(cls.predictions)
        )

    def validate(self, decisions=None, runs=None, selections=None):
        return validate_final_results(
            self.predictions,
            self.decisions if decisions is None else decisions,
            self.metrics,
            self.runs if runs is None else runs,
            self.selections if selections is None else selections
        )

    def test_valid_final_results(self):
        checks = self.validate()

        self.assertTrue(all(checks.values()))

    def test_duplicate_random_selection(self):
        invalid = self.selections.copy()

        invalid.loc[1, "sample_id"] = invalid.loc[0, "sample_id"]

        with self.assertRaises(ValueError):
            self.validate(selections=invalid)

    def test_missing_random_run(self):
        invalid = self.runs.iloc[:-1].copy()

        with self.assertRaises(ValueError):
            self.validate(runs=invalid)

    def test_incorrect_coverage(self):
        invalid = self.runs.copy()

        invalid.loc[0, "retained_samples"] = 7

        with self.assertRaises(ValueError):
            self.validate(runs=invalid)

    def test_invalid_selected_id(self):
        invalid = self.selections.copy()

        invalid.loc[0, "sample_id"] = 999

        with self.assertRaises(ValueError):
            self.validate(selections=invalid)

    def test_wrong_confidence_selection(self):
        invalid = self.decisions.copy()

        invalid["abstained"] = invalid[
            "sample_id"
        ].isin([1, 2])

        invalid["retained"] = ~invalid["abstained"]

        with self.assertRaises(ValueError):
            self.validate(decisions=invalid)


if __name__ == "__main__":
    unittest.main()