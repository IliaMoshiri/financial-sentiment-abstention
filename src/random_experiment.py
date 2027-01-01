import json
from pathlib import Path

from src.abstention import ABSTENTION_RATE
from src.abstention_experiment import (
    load_validation_predictions
)
from src.experiment import file_sha256
from src.random_abstention import (
    MASTER_SEED,
    N_REPETITIONS
)
from src.random_evaluation import (
    run_random_repetitions,
    build_random_report
)
from src.validation import save_report


def run_random_abstention():
    """Evaluate random abstention on validation only."""

    predictions, source_path = (
        load_validation_predictions()
    )

    results_dir = Path("results")

    confidence_path = (
        results_dir / "validation_confidence_metrics.json"
    )

    if not confidence_path.is_file():
        raise FileNotFoundError(
            "Run the confidence abstention stage first."
        )

    with confidence_path.open(
        "r", encoding="utf-8"
    ) as file:
        confidence_metrics = json.load(file)

    source_hash = file_sha256(source_path)

    if confidence_metrics["predictions_sha256"] != source_hash:
        raise ValueError(
            "Confidence and random experiments "
            "must use identical predictions."
        )

    if confidence_metrics["dataset_split"] != "validation":
        raise ValueError("Expected validation results.")

    if (
        confidence_metrics["target_abstention_rate"]
        != ABSTENTION_RATE
    ):
        raise ValueError("Abstention rates do not match.")

    runs, selections = run_random_repetitions(
        predictions,
        repetitions=N_REPETITIONS,
        master_seed=MASTER_SEED,
        rate=ABSTENTION_RATE
    )

    report = build_random_report(
        runs,
        confidence_metrics,
        master_seed=MASTER_SEED,
        rate=ABSTENTION_RATE
    )

    report["dataset_split"] = "validation"
    report["predictions_sha256"] = source_hash

    report["confidence_report_sha256"] = file_sha256(
        confidence_path
    )

    runs.to_csv(
        results_dir / "validation_random_runs.csv",
        index=False
    )

    selections.to_csv(
        results_dir / "validation_random_selections.csv",
        index=False
    )

    save_report(
        report,
        results_dir / "validation_random_metrics.json"
    )

    stats = report["selective_error_rate_statistics"]
    comparison = report["comparison"]
    theory = report["theoretical_expectation"]

    print("\nRandom Abstention Completed")
    print("-" * 45)

    print(f"Dataset split: {report['dataset_split']}")
    print(f"Repetitions: {report['repetitions']}")
    print(f"Master seed: {report['master_seed']}")
    print(f"Total samples: {report['total_samples']}")
    print(f"Retained samples: {report['retained_samples']}")
    print(f"Abstained samples: {report['abstained_samples']}")
    print(f"Actual coverage: {report['actual_coverage']:.4%}")

    print("\nRandom Selective Error Statistics:")

    print(f"Mean: {stats['mean']:.4%}")
    print(f"Standard deviation: {stats['std'] * 100:.4f} pp")
    print(f"Minimum: {stats['min']:.4%}")
    print(f"Maximum: {stats['max']:.4%}")
    print(f"2.5th percentile: {stats['percentile_2_5']:.4%}")
    print(f"97.5th percentile: {stats['percentile_97_5']:.4%}")

    print("\nTheoretical Expectation:")

    print(
        f"Expected selective error: "
        f"{theory['selective_error_rate']:.4%}"
    )

    print(
        f"Expected referred errors: "
        f"{theory['referred_errors']:.4f}"
    )

    print("\nComparison:")

    print(
        f"Confidence selective error: "
        f"{comparison['confidence_selective_error_rate']:.4%}"
    )

    print(
        f"Random mean selective error: "
        f"{comparison['random_mean_selective_error_rate']:.4%}"
    )

    print(
        f"Random minus confidence: "
        f"{comparison['random_minus_confidence_pp']:.4f} pp"
    )

    print(
        f"Random runs better than confidence: "
        f"{comparison['random_runs_better_than_confidence']}"
    )

    print(
        f"Random runs equal to confidence: "
        f"{comparison['random_runs_equal_to_confidence']}"
    )

    print(
        f"Random runs worse than confidence: "
        f"{comparison['random_runs_worse_than_confidence']}"
    )

    print("\nResults saved to results/")