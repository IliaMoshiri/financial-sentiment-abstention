import tempfile
import unittest
from pathlib import Path

from src.dataset import load_dataset
from src.validation import generate_dataset_report


class TestDataset(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "sample.txt"

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_data(self, content):
        self.path.write_text(
            content,
            encoding="iso-8859-1"
        )

    def test_valid_records(self):
        self.write_data(
            "Revenue increased.@positive\n"
            "Revenue decreased.@negative\n"
            "Report published.@neutral\n"
        )

        data, invalid, total = load_dataset(self.path)

        self.assertEqual(len(data), 3)
        self.assertEqual(len(invalid), 0)
        self.assertEqual(total, 3)
        self.assertEqual(
            data["sample_id"].tolist(), [1, 2, 3]
        )

    def test_invalid_records(self):
        self.write_data(
            "Valid sentence.@positive\n"
            "Missing separator\n"
            "Invalid label.@unknown\n"
            "@neutral\n"
            "\n"
        )

        data, invalid, total = load_dataset(self.path)

        self.assertEqual(len(data), 1)
        self.assertEqual(len(invalid), 4)
        self.assertEqual(total, 5)

    def test_sentence_with_at_symbol(self):
        self.write_data(
            "Contact us at info@example.com.@neutral\n"
        )

        data, invalid, _ = load_dataset(self.path)

        self.assertEqual(len(invalid), 0)
        self.assertEqual(
            data.iloc[0]["sentence"],
            "Contact us at info@example.com."
        )

    def test_preserve_original_text(self):
        self.write_data(
            "  Revenue   increased by 15%.  @positive\n"
        )

        data, _, _ = load_dataset(self.path)

        self.assertEqual(
            data.iloc[0]["sentence"],
            "  Revenue   increased by 15%.  "
        )

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset(self.path)

    def test_duplicate_and_conflicting_records(self):
        self.write_data(
            "Revenue increased.@positive\n"
            "Revenue increased.@positive\n"
            "Revenue increased.@negative\n"
            "Report published.@neutral\n"
        )

        data, invalid, total = load_dataset(self.path)

        report = generate_dataset_report(
            data, invalid, total, self.path
        )

        self.assertEqual(
            report["exact_duplicate_records"], 1
        )
        self.assertEqual(
            report["conflicting_label_texts"], 1
        )
        self.assertEqual(
            report["class_distribution"]["positive"], 2
        )
        self.assertEqual(report["valid_records"], 4)


if __name__ == "__main__":
    unittest.main()