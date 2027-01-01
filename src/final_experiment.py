import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from src.abstention import (
    ABSTENTION_RATE,
    apply_confidence_abstention
)
from src.selective_evaluation import evaluate_abstention
from src.random_abstention import (
    MASTER_SEED,
    N_REPETITIONS
)
from src.random_evaluation import (
    run_random_repetitions,
    build_random_report
)
from src.test_integrity import (
    load_verified_inputs,
    read_json
)
from src.test_predictions import generate_test_predictions
from src.statistical_analysis import build_statistical_report
from src.experiment import file_sha256
from src.validation import save_report


RESULTS_DIR = Path("results")


def validate_final_results(
    predictions,
    decisions,
    confidence_metrics,
    random_runs,
    random_selections
):
    """Check final experiment consistency."""

    N = len(predictions)
    m = int(N * ABSTENTION_RATE)
    n = N - m

    if len(decisions) != N:
        raise ValueError("Missing confidence decisions.")

    if int(decisions["abstained"].sum()) != m:
        raise ValueError("Incorrect abstention count.")

    if int(decisions["retained"].sum()) != n:
        raise ValueError("Incorrect retained count.")

    if not (
        decisions["retained"] == ~decisions["abstained"]
    ).all():
        raise ValueError("Inconsistent decisions.")

    if set(decisions["sample_id"]) != set(predictions["sample_id"]):
        raise ValueError("Confidence sample IDs mismatch.")

    expected_ids = set(
        predictions.sort_values(
            ["confidence", "sample_id"]
        ).head(m)["sample_id"]
    )

    observed_ids = set(
        decisions.loc[
            decisions["abstained"], "sample_id"
        ]
    )

    if expected_ids != observed_ids:
        raise ValueError("Incorrect confidence selection.")

    if len(random_runs) != N_REPETITIONS:
        raise ValueError("Incorrect repetition count.")

    if random_runs["run"].tolist() != list(
        range(1, N_REPETITIONS + 1)
    ):
        raise ValueError("Incorrect run identifiers.")

    if not (random_runs["retained_samples"] == n).all():
        raise ValueError("Different retained counts.")

    if not (random_runs["abstained_samples"] == m).all():
        raise ValueError("Different abstention counts.")

    if len(random_selections) != N_REPETITIONS * m:
        raise ValueError("Incorrect selection record count.")

    if random_selections.duplicated(
        ["run", "sample_id"]
    ).any():
        raise ValueError("Duplicate random selections.")

    counts = random_selections.groupby("run").size()

    if set(counts.index) != set(random_runs["run"]):
        raise ValueError("Missing random run selections.")

    if not (counts == m).all():
        raise ValueError("Incorrect per-run selection count.")

    if not set(random_selections["sample_id"]).issubset(
        set(predictions["sample_id"])
    ):
        raise ValueError("Invalid randomly selected IDs.")

    total_errors = int(
        (~predictions["is_correct"]).sum()
    )

    errors = predictions.set_index(
        "sample_id"
    )["is_correct"].map(lambda correct: int(not correct))

    observed_random_errors = (
        random_selections.assign(
            error=random_selections["sample_id"].map(errors)
        ).groupby("run")["error"].sum()
    )

    np.testing.assert_array_equal(
        observed_random_errors.reindex(random_runs["run"]),
        random_runs["referred_errors"]
    )

    if not (
        random_runs["retained_errors"]
        + random_runs["referred_errors"]
        == total_errors
    ).all():
        raise ValueError("Random error accounting mismatch.")

    retained_errors = int(
        (~decisions.loc[
            decisions["retained"], "is_correct"
        ]).sum()
    )

    if confidence_metrics["retained_summary"][
        "incorrect_predictions"
    ] != retained_errors:
        raise ValueError("Confidence error accounting mismatch.")

    return {
        "confidence_selection_verified": True,
        "equal_policy_coverage": True,
        "random_repetitions_verified": True,
        "no_duplicate_random_selections": True,
        "valid_selection_ids": True,
        "error_accounting_verified": True
    }


def run_final_experiment(model_path, dataset_path):
    """Run the final frozen-model test evaluation."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model, test_data, integrity = load_verified_inputs(
        model_path,
        dataset_path
    )

    integrity["library_versions"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__
    }

    integrity["experiment_settings"] = {
        "abstention_rate": ABSTENTION_RATE,
        "random_repetitions": N_REPETITIONS,
        "master_seed": MASTER_SEED,
        "random_generator": "PCG64",
        "confidence_tie_breaker": "sample_id ascending"
    }

    integrity_path = RESULTS_DIR / "test_integrity_report.json"

    if integrity_path.exists():
        previous = read_json(integrity_path)

        if previous != integrity:
            raise ValueError(
                "Frozen experiment inputs have changed."
            )

    save_report(integrity, integrity_path)

    predictions = generate_test_predictions(
        model, test_data
    )

    prediction_path = RESULTS_DIR / "test_predictions.csv"

    predictions.to_csv(
        prediction_path, index=False
    )

    prediction_hash = file_sha256(prediction_path)

    confidence_decisions = apply_confidence_abstention(
        predictions,
        rate=ABSTENTION_RATE
    )

    confidence_metrics = evaluate_abstention(
        confidence_decisions
    )

    confidence_metrics.update({
        "policy": "confidence-based abstention",
        "dataset_split": "test",
        "target_abstention_rate": ABSTENTION_RATE,
        "predictions_sha256": prediction_hash
    })

    full_metrics = dict(
        confidence_metrics["full_classification_metrics"]
    )

    full_metrics.update({
        "policy": "full coverage",
        "dataset_split": "test",
        "actual_coverage": 1.0,
        "predictions_sha256": prediction_hash
    })

    random_runs, random_selections = (
        run_random_repetitions(
            predictions,
            repetitions=N_REPETITIONS,
            master_seed=MASTER_SEED,
            rate=ABSTENTION_RATE
        )
    )

    random_metrics = build_random_report(
        random_runs,
        confidence_metrics,
        master_seed=MASTER_SEED,
        rate=ABSTENTION_RATE
    )

    random_metrics.update({
        "dataset_split": "test",
        "predictions_sha256": prediction_hash
    })

    statistical_report = build_statistical_report(
        confidence_metrics,
        random_metrics
    )

    statistical_report.update({
        "dataset_split": "test",
        "predictions_sha256": prediction_hash
    })

    checks = validate_final_results(
        predictions,
        confidence_decisions,
        confidence_metrics,
        random_runs,
        random_selections
    )

    if file_sha256(model_path) != integrity["model_sha256"]:
        raise ValueError("Model file changed during evaluation.")

    statistical_report["validation_checks"] = checks

    confidence_decisions.to_csv(
        RESULTS_DIR / "test_confidence_decisions.csv",
        index=False
    )

    random_runs.to_csv(
        RESULTS_DIR / "test_random_runs.csv",
        index=False
    )

    random_selections.to_csv(
        RESULTS_DIR / "test_random_selections.csv",
        index=False
    )

    save_report(
        full_metrics,
        RESULTS_DIR / "test_full_metrics.json"
    )

    save_report(
        confidence_metrics,
        RESULTS_DIR / "test_confidence_metrics.json"
    )

    save_report(
        random_metrics,
        RESULTS_DIR / "test_random_metrics.json"
    )

    save_report(
        statistical_report,
        RESULTS_DIR / "test_statistical_report.json"
    )

    stats = random_metrics[
        "selective_error_rate_statistics"
    ]

    effect = statistical_report["primary_effect"]
    exact = statistical_report["exact_test"]

    summary = pd.DataFrame([
        {
            "policy": "full coverage",
            "coverage": 1.0,
            "error_rate": full_metrics["error_rate"],
            "accuracy": full_metrics["accuracy"]
        },
        {
            "policy": "confidence-based abstention",
            "coverage": confidence_metrics["actual_coverage"],
            "error_rate": confidence_metrics["selective_error_rate"],
            "accuracy": 1 - confidence_metrics["selective_error_rate"]
        },
        {
            "policy": "random abstention mean",
            "coverage": random_metrics["actual_coverage"],
            "error_rate": stats["mean"],
            "accuracy": 1 - stats["mean"]
        }
    ])

    summary.to_csv(
        RESULTS_DIR / "test_comparison.csv",
        index=False
    )

    print("\nFinal Test Evaluation Completed")
    print("-" * 50)

    print(f"Test samples: {len(predictions)}")
    print(f"Retained samples: {confidence_metrics['retained_samples']}")
    print(f"Abstained samples: {confidence_metrics['abstained_samples']}")
    print(f"Actual coverage: {confidence_metrics['actual_coverage']:.4%}")

    print("\nFull Coverage:")
    print(f"Accuracy: {full_metrics['accuracy']:.4%}")
    print(f"Error rate: {full_metrics['error_rate']:.4%}")
    print(f"Macro F1: {full_metrics['macro_f1']:.4f}")

    print("\nConfidence-based Abstention:")
    print(f"Selective error: {confidence_metrics['selective_error_rate']:.4%}")
    print(f"Absolute reduction: {confidence_metrics['absolute_error_reduction_pp']:.4f} pp")
    print(f"Fraction of errors referred: {confidence_metrics['fraction_of_errors_referred']:.4%}")

    print("\nRandom Abstention:")
    print(f"Repetitions: {N_REPETITIONS}")
    print(f"Mean error: {stats['mean']:.4%}")
    print(f"Standard deviation: {stats['std'] * 100:.4f} pp")
    print(f"Minimum: {stats['min']:.4%}")
    print(f"Maximum: {stats['max']:.4%}")
    print(f"2.5th percentile: {stats['percentile_2_5']:.4%}")
    print(f"97.5th percentile: {stats['percentile_97_5']:.4%}")

    print("\nStatistical Analysis:")
    print(f"Random minus confidence: {effect['difference_pp']:.4f} pp")

    for key, value in exact["parameters"].items():
        print(f"{key}: {value}")

    print(f"Exact p-value: {exact['p_value']:.12e}")

    print("\nClass Coverage:")

    for label, values in confidence_metrics["class_coverage"].items():
        print(f"{label}: {values['coverage']:.4%}")

    print("\nAll final consistency checks passed.")
    print("Results saved to results/")