import unittest

import pandas as pd

from src.random_abstention import (
    create_run_seeds,
    select_random_samples,
    apply_random_abstention
)


class TestRandomAbstention(unittest.TestCase):

    def setUp(self):
        self.predictions = pd.DataFrame({
            "sample_id": list(range(1, 101)),
            "confidence": [0.7] * 100,
            "true_label": ["positive"] * 100,
            "predicted_label": ["neutral"] * 100
        })

        self.ids = self.predictions["sample_id"]

    def test_selection_count(self):
        selected = select_random_samples(
            self.ids, seed=42
        )

        self.assertEqual(len(selected), 20)

    def test_floor_rounding(self):
        selected = select_random_samples(
            self.ids.iloc[:97],
            seed=42
        )

        self.assertEqual(len(selected), 19)

    def test_without_replacement(self):
        selected = select_random_samples(
            self.ids, seed=42
        )

        self.assertEqual(
            len(selected),
            len(set(selected))
        )

    def test_selected_ids_are_valid(self):
        selected = select_random_samples(
            self.ids, seed=42
        )

        self.assertTrue(
            set(selected).issubset(set(self.ids))
        )

    def test_reproducibility(self):
        first = select_random_samples(
            self.ids, seed=42
        )

        second = select_random_samples(
            self.ids, seed=42
        )

        self.assertEqual(first, second)

    def test_input_order_independence(self):
        shuffled = self.ids.sample(
            frac=1, random_state=7
        )

        first = select_random_samples(
            self.ids, seed=42
        )

        second = select_random_samples(
            shuffled, seed=42
        )

        self.assertEqual(first, second)

    def test_prediction_independence(self):
        modified = self.predictions.copy()

        modified["confidence"] = 0.99
        modified["true_label"] = "negative"
        modified["predicted_label"] = "positive"

        first = apply_random_abstention(
            self.predictions, seed=42
        )

        second = apply_random_abstention(
            modified, seed=42
        )

        self.assertEqual(
            first["abstained"].tolist(),
            second["abstained"].tolist()
        )

    def test_selection_without_prediction_columns(self):
        candidates = self.predictions[["sample_id"]]

        decisions = apply_random_abstention(
            candidates, seed=42
        )

        self.assertEqual(
            int(decisions["abstained"].sum()),
            20
        )

    def test_independent_random_streams(self):
        seeds = create_run_seeds(42, 100)

        self.assertEqual(len(seeds), 100)

        keys = {
            seed.spawn_key for seed in seeds
        }

        self.assertEqual(len(keys), 100)

        selections = {
            tuple(
                select_random_samples(self.ids, seed)
            )
            for seed in seeds
        }

        self.assertGreater(len(selections), 1)

    def test_seed_stream_reproducibility(self):
        first = create_run_seeds(42, 5)
        second = create_run_seeds(42, 5)

        for seed_a, seed_b in zip(first, second):
            self.assertEqual(
                select_random_samples(self.ids, seed_a),
                select_random_samples(self.ids, seed_b)
            )

    def test_duplicate_ids(self):
        invalid = pd.Series([1, 1, 2, 3, 4])

        with self.assertRaises(ValueError):
            select_random_samples(invalid, seed=42)

    def test_original_predictions_unchanged(self):
        original = self.predictions.copy(deep=True)

        apply_random_abstention(
            self.predictions, seed=42
        )

        pd.testing.assert_frame_equal(
            self.predictions,
            original
        )


if __name__ == "__main__":
    unittest.main()