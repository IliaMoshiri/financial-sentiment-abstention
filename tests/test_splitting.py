import unittest

import pandas as pd

from src.splitting import (
    split_dataset,
    validate_splits,
    generate_split_report
)


class TestSplitting(unittest.TestCase):

    def setUp(self):
        labels = (
            ["neutral"] * 60
            + ["positive"] * 30
            + ["negative"] * 10
        )

        self.data = pd.DataFrame({
            "sample_id": range(1, 101),
            "sentence": [
                f"Financial sentence {i}"
                for i in range(1, 101)
            ],
            "label": labels
        })

    def test_split_sizes(self):
        splits = split_dataset(self.data)

        self.assertEqual(len(splits["train"]), 60)
        self.assertEqual(len(splits["validation"]), 20)
        self.assertEqual(len(splits["test"]), 20)

    def test_no_overlap_and_complete_coverage(self):
        splits = split_dataset(self.data)

        checks = validate_splits(self.data, splits)

        self.assertTrue(all(checks.values()))

    def test_reproducibility(self):
        first = split_dataset(self.data)
        second = split_dataset(self.data)

        for name in first:
            pd.testing.assert_frame_equal(
                first[name], second[name]
            )

    def test_class_distribution(self):
        splits = split_dataset(self.data)

        expected = {
            "train": {
                "neutral": 36,
                "positive": 18,
                "negative": 6
            },
            "validation": {
                "neutral": 12,
                "positive": 6,
                "negative": 2
            },
            "test": {
                "neutral": 12,
                "positive": 6,
                "negative": 2
            }
        }

        for name, subset in splits.items():
            counts = subset["label"].value_counts().to_dict()

            self.assertEqual(counts, expected[name])

    def test_split_report(self):
        splits = split_dataset(self.data)

        report = generate_split_report(self.data, splits)

        self.assertEqual(report["random_state"], 42)
        self.assertEqual(report["total_records"], 100)

        self.assertTrue(
            all(report["validation_checks"].values())
        )

    def test_detect_invalid_overlap(self):
        splits = split_dataset(self.data)

        splits["test"] = pd.concat(
            [splits["test"], splits["train"].iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            validate_splits(self.data, splits)

    def test_stable_input_order(self):
        shuffled = self.data.sample(
            frac=1,
            random_state=7
        )

        first = split_dataset(self.data)
        second = split_dataset(shuffled)

        for name in first:
            pd.testing.assert_frame_equal(
                first[name], second[name]
            )


if __name__ == "__main__":
    unittest.main()