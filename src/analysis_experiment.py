from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis_integrity import load_analysis_inputs
from src.risk_coverage import calculate_risk_coverage
from src.error_analysis import (
    extract_high_confidence_errors,
    create_review_template,
    summarize_error_analysis
)
from src.visualization import generate_all_figures
from src.experiment import file_sha256
from src.validation import save_report


def build_quantitative_summary(data):
    full = data["full"]
    confidence = data["confidence"]
    random = data["random"]

    retained = confidence["retained_classification_metrics"]

    class_analysis = {}

    for label in ("negative", "neutral", "positive"):
        coverage = confidence["class_coverage"][label]

        random_coverage = random[
            "class_coverage_statistics"
        ][label]["mean"]

        class_analysis[label] = {
            "full_samples": coverage["total_samples"],
            "retained_samples": coverage["retained_samples"],
            "confidence_coverage": coverage["coverage"],
            "random_mean_coverage": random_coverage,
            "coverage_difference_pp": (
                coverage["coverage"] - random_coverage
            ) * 100,
            "full_recall": full[
                "per_class_metrics"
            ][label]["recall"],
            "retained_recall": retained[
                "per_class_metrics"
            ][label]["recall"],
            "correct_retained_fraction_of_original_class": (
                coverage["retained_correct"]
                / coverage["total_samples"]
            )
        }

    coverages = [
        values["confidence_coverage"]
        for values in class_analysis.values()
    ]

    return {
        "full_error_rate": full["error_rate"],
        "confidence_error_rate": confidence["selective_error_rate"],
        "random_mean_error_rate": random[
            "selective_error_rate_statistics"
        ]["mean"],
        "primary_effect_pp": data["statistics"][
            "primary_effect"
        ]["difference_pp"],
        "absolute_error_reduction_pp": confidence[
            "absolute_error_reduction_pp"
        ],
        "full_macro_f1": full["macro_f1"],
        "retained_macro_f1": retained["macro_f1"],
        "macro_f1_change": (
            retained["macro_f1"] - full["macro_f1"]
        ),
        "fraction_of_errors_referred": confidence[
            "fraction_of_errors_referred"
        ],
        "class_coverage_gap_pp": (
            max(coverages) - min(coverages)
        ) * 100,
        "class_analysis": class_analysis,
        "interpretation_scope": (
            "Metrics describe a fixed model and held-out test set. "
            "Retained classification metrics are conditional "
            "on the selected subset."
        )
    }


def validate_risk_coverage(risk, data):
    """Check risk-coverage endpoints and primary setting."""

    primary = risk.loc[
        risk["is_primary_operating_point"]
    ].iloc[0]

    full = risk.loc[
        risk["target_coverage"] == 1.0
    ].iloc[0]

    np.testing.assert_allclose(
        primary["actual_coverage"],
        data["confidence"]["actual_coverage"],
        rtol=0,
        atol=1e-12
    )

    np.testing.assert_allclose(
        primary["confidence_error_rate"],
        data["confidence"]["selective_error_rate"],
        rtol=0,
        atol=1e-12
    )

    np.testing.assert_allclose(
        full["confidence_error_rate"],
        data["full"]["error_rate"],
        rtol=0,
        atol=1e-12
    )

    if primary["retained_samples"] != data["confidence"][
        "retained_samples"
    ]:
        raise ValueError("Primary retained count mismatch.")

    if not risk["actual_coverage"].is_monotonic_increasing:
        raise ValueError("Invalid coverage ordering.")

    if not (
        risk["retained_samples"] + risk["abstained_samples"]
        == risk["total_samples"]
    ).all():
        raise ValueError("Invalid risk-coverage counts.")


def run_analysis():
    results_dir = Path("results")
    figures_dir = Path("figures")

    data = load_analysis_inputs(results_dir)

    test_path = Path("data/processed/test.csv")

    if file_sha256(test_path) != data["integrity"]["test_sha256"]:
        raise ValueError("Test dataset hash mismatch.")

    test_data = pd.read_csv(
        test_path,
        keep_default_na=False
    )

    risk = calculate_risk_coverage(
        data["predictions"]
    )

    validate_risk_coverage(risk, data)

    errors = extract_high_confidence_errors(
        data["decisions"],
        test_data
    )

    error_report = summarize_error_analysis(
        data["predictions"],
        errors
    )

    quantitative = build_quantitative_summary(data)

    error_report["quantitative_analysis"] = quantitative

    error_report["predictions_sha256"] = data[
        "predictions_sha256"
    ]

    error_report["test_sha256"] = file_sha256(test_path)

    error_report["validation_checks"] = data["checks"]

    risk.to_csv(
        results_dir / "risk_coverage.csv",
        index=False
    )

    errors.to_csv(
        results_dir / "high_confidence_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    review_dir = results_dir / "error_reviews"
    review_dir.mkdir(parents=True, exist_ok=True)

    review = create_review_template(errors)

    for researcher in ("ilia", "behdad"):
        path = review_dir / f"{researcher}_review.csv"

        # Preserve completed or partially completed reviews.
        if not path.exists():
            review.to_csv(
                path,
                index=False,
                encoding="utf-8-sig"
            )

    save_report(
        error_report,
        results_dir / "error_analysis_report.json"
    )

    generate_all_figures(
        data,
        risk,
        figures_dir
    )

    print("\nScientific Analysis Completed")
    print("-" * 50)

    print("\nRisk-Coverage Results:")

    print(
        risk[
            [
                "target_coverage",
                "actual_coverage",
                "retained_samples",
                "confidence_error_rate",
                "random_expected_error_rate"
            ]
        ].to_string(index=False)
    )

    print("\nQuantitative Analysis:")

    print(
        f"Primary effect: "
        f"{quantitative['primary_effect_pp']:.4f} pp"
    )

    print(
        f"Macro-F1 change: "
        f"{quantitative['macro_f1_change']:.6f}"
    )

    print(
        f"Class coverage gap: "
        f"{quantitative['class_coverage_gap_pp']:.4f} pp"
    )

    print("\nHigh-Confidence Errors:")

    print(f"Selected errors: {len(errors)}")

    print(
        f"Retained: "
        f"{error_report['selected_retained_errors']}"
    )

    print(
        f"Abstained: "
        f"{error_report['selected_abstained_errors']}"
    )

    print("\nFigures generated: 6 PNG + 6 PDF")
    print("Independent review templates created.")
    print("Human qualitative review is pending.")