from src.evaluation import LABELS, evaluate_predictions


def summarize_predictions(predictions):
    """Count correct and incorrect predictions."""

    total = len(predictions)

    correct = int(
        (
            predictions["true_label"]
            == predictions["predicted_label"]
        ).sum()
    )

    incorrect = total - correct

    return {
        "total_samples": total,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "error_rate": incorrect / total if total else None
    }


def calculate_class_coverage(decisions):
    """Calculate retained coverage for each true class."""

    report = {}

    for label in LABELS:
        class_data = decisions.loc[
            decisions["true_label"] == label
        ]

        retained = class_data.loc[
            class_data["retained"]
        ]

        abstained = class_data.loc[
            class_data["abstained"]
        ]

        total = len(class_data)

        report[label] = {
            "total_samples": total,
            "retained_samples": len(retained),
            "abstained_samples": len(abstained),
            "coverage": (
                len(retained) / total if total else None
            ),
            "retained_correct": int(
                (
                    retained["true_label"]
                    == retained["predicted_label"]
                ).sum()
            ),
            "retained_incorrect": int(
                (
                    retained["true_label"]
                    != retained["predicted_label"]
                ).sum()
            )
        }

    return report


def evaluate_abstention(decisions):
    """Evaluate an abstention policy at fixed coverage."""

    if decisions.empty:
        raise ValueError("No predictions to evaluate.")

    if not decisions["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs detected.")

    if decisions[["retained", "abstained"]].isna().any().any():
        raise ValueError("Missing abstention decisions.")

    if not decisions["retained"].eq(
        ~decisions["abstained"]
    ).all():
        raise ValueError("Inconsistent abstention decisions.")

    retained = decisions.loc[
        decisions["retained"]
    ]

    abstained = decisions.loc[
        decisions["abstained"]
    ]

    if retained.empty:
        raise ValueError("No retained predictions.")

    full_summary = summarize_predictions(decisions)
    retained_summary = summarize_predictions(retained)
    abstained_summary = summarize_predictions(abstained)

    full_error = full_summary["error_rate"]
    selective_error = retained_summary["error_rate"]

    absolute_reduction = full_error - selective_error

    total_errors = full_summary["incorrect_predictions"]

    referred_errors = abstained_summary[
        "incorrect_predictions"
    ]

    return {
        "total_samples": len(decisions),
        "retained_samples": len(retained),
        "abstained_samples": len(abstained),
        "actual_coverage": len(retained) / len(decisions),
        "actual_abstention_rate": (
            len(abstained) / len(decisions)
        ),
        "full_coverage_error_rate": full_error,
        "selective_error_rate": selective_error,
        "absolute_error_reduction": absolute_reduction,
        "absolute_error_reduction_pp": (
            absolute_reduction * 100
        ),
        "relative_error_reduction": (
            absolute_reduction / full_error
            if full_error > 0 else None
        ),
        "fraction_of_errors_referred": (
            referred_errors / total_errors
            if total_errors > 0 else None
        ),
        "full_summary": full_summary,
        "retained_summary": retained_summary,
        "abstained_summary": abstained_summary,
        "class_coverage": calculate_class_coverage(
            decisions
        ),
        "full_classification_metrics": evaluate_predictions(
            decisions
        ),
        "retained_classification_metrics": evaluate_predictions(
            retained
        )
    }