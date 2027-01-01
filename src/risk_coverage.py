import pandas as pd

from src.abstention import apply_confidence_abstention
from src.selective_evaluation import evaluate_abstention


TARGET_COVERAGES = (50, 60, 70, 80, 90, 100)


def calculate_risk_coverage(predictions):
    """Evaluate descriptive risk at predefined coverages."""

    if predictions.empty:
        raise ValueError("Predictions must not be empty.")

    records = []

    for target in TARGET_COVERAGES:
        abstention_rate = (100 - target) / 100

        decisions = apply_confidence_abstention(
            predictions,
            rate=abstention_rate
        )

        metrics = evaluate_abstention(decisions)

        records.append({
            "target_coverage": target / 100,
            "actual_coverage": metrics["actual_coverage"],
            "total_samples": metrics["total_samples"],
            "retained_samples": metrics["retained_samples"],
            "abstained_samples": metrics["abstained_samples"],
            "retained_errors": metrics[
                "retained_summary"
            ]["incorrect_predictions"],
            "confidence_error_rate": metrics[
                "selective_error_rate"
            ],
            "random_expected_error_rate": metrics[
                "full_coverage_error_rate"
            ],
            "absolute_error_reduction_pp": metrics[
                "absolute_error_reduction_pp"
            ],
            "is_primary_operating_point": target == 80
        })

    return pd.DataFrame(records)