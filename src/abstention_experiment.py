from pathlib import Path

import numpy as np
import pandas as pd

from src.abstention import (
    ABSTENTION_RATE,
    apply_confidence_abstention
)
from src.selective_evaluation import evaluate_abstention
from src.evaluation import LABELS
from src.validation import save_report
from src.experiment import file_sha256


def load_validation_predictions():
    """Load and validate saved validation predictions."""

    path = Path("results/validation_predictions.csv")

    if not path.is_file():
        raise FileNotFoundError(
            "Run the baseline training stage first."
        )

    predictions = pd.read_csv(
        path,
        float_precision="round_trip"
    )

    probability_columns = [
        f"prob_{label}" for label in LABELS
    ]

    required_columns = {
        "sample_id",
        "true_label",
        "predicted_label",
        "confidence",
        *probability_columns
    }

    if not required_columns.issubset(predictions.columns):
        raise ValueError("Missing prediction columns.")

    if predictions.empty:
        raise ValueError("Empty prediction file.")

    if predictions["sample_id"].isna().any():
        raise ValueError("Missing sample IDs.")

    if not predictions["sample_id"].is_unique:
        raise ValueError("Duplicate prediction IDs.")

    if not predictions["true_label"].isin(LABELS).all():
        raise ValueError("Invalid true labels.")

    probabilities = predictions[
        probability_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid class probabilities.")

    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Probabilities outside [0, 1].")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
        rtol=0
    ):
        raise ValueError("Class probabilities do not sum to 1.")

    expected_confidence = probabilities.max(axis=1)

    if not np.allclose(
        predictions["confidence"],
        expected_confidence,
        atol=1e-12,
        rtol=0
    ):
        raise ValueError("Incorrect confidence scores.")

    expected_labels = np.array(LABELS)[
        probabilities.argmax(axis=1)
    ]

    if not np.array_equal(
        predictions["predicted_label"],
        expected_labels
    ):
        raise ValueError("Inconsistent predicted labels.")

    # Verify validation membership
    assignments = pd.read_csv(
        "results/split_assignments.csv"
    )

    validation_ids = set(
        assignments.loc[
            assignments["split"] == "validation",
            "sample_id"
        ]
    )

    if set(predictions["sample_id"]) != validation_ids:
        raise ValueError(
            "Predictions do not match the validation split."
        )

    predictions["confidence"] = expected_confidence

    predictions["is_correct"] = (
        predictions["true_label"]
        == predictions["predicted_label"]
    )

    return predictions, path


def run_confidence_abstention():
    """Evaluate confidence abstention on validation only."""

    predictions, source_path = load_validation_predictions()

    decisions = apply_confidence_abstention(
        predictions,
        ABSTENTION_RATE
    )

    report = evaluate_abstention(decisions)

    report["policy"] = "confidence-based abstention"
    report["dataset_split"] = "validation"
    report["target_abstention_rate"] = ABSTENTION_RATE
    report["selection_order"] = [
        "confidence ascending",
        "sample_id ascending"
    ]

    report["predictions_sha256"] = file_sha256(
        source_path
    )

    results_dir = Path("results")

    decisions.to_csv(
        results_dir / "validation_confidence_decisions.csv",
        index=False
    )

    save_report(
        report,
        results_dir / "validation_confidence_metrics.json"
    )

    print("\nConfidence-based Abstention Completed")
    print("-" * 45)

    print(f"Dataset split: {report['dataset_split']}")
    print(f"Total samples: {report['total_samples']}")
    print(f"Retained samples: {report['retained_samples']}")
    print(f"Abstained samples: {report['abstained_samples']}")
    print(f"Actual coverage: {report['actual_coverage']:.4%}")

    print(
        f"Full coverage error: "
        f"{report['full_coverage_error_rate']:.4%}"
    )

    print(
        f"Selective error: "
        f"{report['selective_error_rate']:.4%}"
    )

    print(
        f"Absolute error reduction: "
        f"{report['absolute_error_reduction_pp']:.4f} pp"
    )

    relative = report["relative_error_reduction"]
    fraction = report["fraction_of_errors_referred"]

    print(
        "Relative error reduction: "
        + (f"{relative:.4%}" if relative is not None else "N/A")
    )

    print(
        "Fraction of errors referred: "
        + (f"{fraction:.4%}" if fraction is not None else "N/A")
    )

    print("\nClass Coverage:")

    for label, stats in report["class_coverage"].items():
        coverage = stats["coverage"]

        value = (
            f"{coverage:.4%}"
            if coverage is not None else "N/A"
        )

        print(f"{label}: {value}")

    print("\nResults saved to results/")