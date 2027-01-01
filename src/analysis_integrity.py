from pathlib import Path

import numpy as np
import pandas as pd

from src.experiment import file_sha256
from src.test_integrity import read_json
from src.final_experiment import validate_final_results
from src.selective_evaluation import evaluate_abstention
from src.random_evaluation import build_random_report
from src.statistical_analysis import build_statistical_report


def compare_reports(actual, expected):
    """Compare recomputed metrics with saved metrics."""

    if isinstance(actual, dict):
        for key, value in actual.items():
            compare_reports(value, expected[key])

    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError("Report length mismatch.")

        for first, second in zip(actual, expected):
            compare_reports(first, second)

    elif isinstance(actual, float):
        if not np.isclose(
            actual, expected, rtol=0, atol=1e-12
        ):
            raise ValueError("Numeric report mismatch.")

    elif actual != expected:
        raise ValueError("Report value mismatch.")


def load_analysis_inputs(results_dir="results"):
    """Load and verify saved test experiment artifacts."""

    root = Path(results_dir)

    predictions_path = root / "test_predictions.csv"

    predictions = pd.read_csv(
        predictions_path,
        float_precision="round_trip",
        keep_default_na=False
    )

    decisions = pd.read_csv(
        root / "test_confidence_decisions.csv",
        float_precision="round_trip",
        keep_default_na=False
    )

    random_runs = pd.read_csv(
        root / "test_random_runs.csv",
        float_precision="round_trip"
    )

    random_selections = pd.read_csv(
        root / "test_random_selections.csv"
    )

    full = read_json(root / "test_full_metrics.json")

    confidence = read_json(
        root / "test_confidence_metrics.json"
    )

    random = read_json(
        root / "test_random_metrics.json"
    )

    statistics = read_json(
        root / "test_statistical_report.json"
    )

    integrity = read_json(
        root / "test_integrity_report.json"
    )

    prediction_hash = file_sha256(predictions_path)

    for report in (full, confidence, random, statistics):
        if report["predictions_sha256"] != prediction_hash:
            raise ValueError("Prediction hash mismatch.")

        if report["dataset_split"] != "test":
            raise ValueError("Unexpected dataset split.")

    if not predictions["sample_id"].is_unique:
        raise ValueError("Duplicate prediction IDs.")

    probabilities = predictions[
        ["prob_negative", "prob_neutral", "prob_positive"]
    ].to_numpy()

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probability outside valid range.")

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        rtol=0,
        atol=1e-10
    )

    np.testing.assert_allclose(
        probabilities.max(axis=1),
        predictions["confidence"],
        rtol=0,
        atol=1e-12
    )

    labels = np.array(["negative", "neutral", "positive"])

    np.testing.assert_array_equal(
        labels[probabilities.argmax(axis=1)],
        predictions["predicted_label"]
    )

    if not predictions["true_label"].isin(labels).all():
        raise ValueError("Invalid true labels.")

    expected_correct = (
        predictions["true_label"]
        == predictions["predicted_label"]
    )

    np.testing.assert_array_equal(
        expected_correct,
        predictions["is_correct"]
    )

    pd.testing.assert_frame_equal(
        predictions.sort_values("sample_id").reset_index(drop=True),
        decisions[predictions.columns].sort_values(
            "sample_id"
        ).reset_index(drop=True)
    )

    checks = validate_final_results(
        predictions,
        decisions,
        confidence,
        random_runs,
        random_selections
    )

    recomputed = evaluate_abstention(decisions)

    compare_reports(recomputed, confidence)

    compare_reports(
        recomputed["full_classification_metrics"],
        full
    )

    compare_reports(
        build_random_report(random_runs, confidence),
        random
    )

    compare_reports(
        build_statistical_report(confidence, random),
        statistics
    )

    return {
        "predictions": predictions,
        "decisions": decisions,
        "random_runs": random_runs,
        "random_selections": random_selections,
        "full": full,
        "confidence": confidence,
        "random": random,
        "statistics": statistics,
        "integrity": integrity,
        "predictions_sha256": prediction_hash,
        "checks": checks
    }