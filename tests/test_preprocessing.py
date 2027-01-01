import unittest

import pandas as pd

from src.preprocessing import (
    normalize_whitespace,
    preprocess_dataset
)


class TestPreprocessing(unittest.TestCase):

    def make_data(self, records):
        return pd.DataFrame(
            records,
            columns=["sample_id", "sentence", "label"]
        )

    def test_whitespace_normalization(self):
        text = "  Revenue \t increased   by 15%.  "

        self.assertEqual(
            normalize_whitespace(text),
            "Revenue increased by 15%."
        )

    def test_preserve_financial_information(self):
        text = "Profit did not increase: -12.5%, EUR 100."

        self.assertEqual(
            normalize_whitespace(text),
            text
        )

    def test_duplicate_removal(self):
        data = self.make_data([
            (1, "Revenue increased.", "positive"),
            (2, "Revenue  increased.", "positive"),
            (3, "Report published.", "neutral")
        ])

        cleaned, report = preprocess_dataset(data)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(report["removed_duplicate_records"], 1)
        self.assertEqual(cleaned["sample_id"].tolist(), [1, 3])

    def test_conflicting_label_removal(self):
        data = self.make_data([
            (1, "Revenue increased.", "positive"),
            (2, "Revenue increased.", "negative"),
            (3, "Revenue  increased.", "positive"),
            (4, "Report published.", "neutral")
        ])

        cleaned, report = preprocess_dataset(data)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(report["removed_conflicting_records"], 3)
        self.assertEqual(report["conflicting_unique_texts"], 1)
        self.assertEqual(report["removed_duplicate_records"], 0)
        self.assertEqual(cleaned["sample_id"].tolist(), [4])

    def test_invalid_record_removal(self):
        data = self.make_data([
            (1, "   ", "neutral"),
            (2, "Invalid label.", "unknown"),
            (3, "Valid sentence.", "positive")
        ])

        cleaned, report = preprocess_dataset(data)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(report["removed_invalid_records"], 2)

    def test_original_data_unchanged(self):
        data = self.make_data([
            (1, "Revenue   increased.", "positive")
        ])

        original = data.copy(deep=True)

        preprocess_dataset(data)

        pd.testing.assert_frame_equal(data, original)

    def test_stable_sample_order(self):
        data = self.make_data([
            (3, "Revenue increased.", "positive"),
            (2, "Report published.", "neutral"),
            (1, "Revenue increased.", "positive")
        ])

        cleaned, _ = preprocess_dataset(data)

        self.assertEqual(
            cleaned["sample_id"].tolist(), [1, 2]
        )

    def test_removal_accounting(self):
        data = self.make_data([
            (1, "Sentence A", "positive"),
            (2, "Sentence A", "positive"),
            (3, "Sentence B", "negative"),
            (4, "Sentence B", "positive"),
            (5, "", "neutral"),
            (6, "Sentence C", "neutral")
        ])

        cleaned, report = preprocess_dataset(data)

        total_removed = (
            report["removed_invalid_records"]
            + report["removed_conflicting_records"]
            + report["removed_duplicate_records"]
        )

        self.assertEqual(
            len(data), len(cleaned) + total_removed
        )

        self.assertEqual(report["removed_records"], total_removed)


if __name__ == "__main__":
    unittest.main()