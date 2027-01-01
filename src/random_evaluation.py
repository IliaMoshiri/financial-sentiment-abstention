import numpy as np
import pandas as pd

from src.abstention import ABSTENTION_RATE
from src.random_abstention import (
    MASTER_SEED,
    N_REPETITIONS,
    create_run_seeds,
    apply_random_abstention
)
from src.selective_evaluation import evaluate_abstention


def summarize_values(values):
    """Calculate descriptive statistics."""

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        raise ValueError("No values to summarize.")

    if not np.isfinite(values).all():
        raise ValueError("Non-finite statistical values.")

    return {
        "mean": float(np.mean(values)),
        "std": (
            float(np.std(values, ddof=1))
            if len(values) > 1 else None
        ),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "percentile_2_5": float(
            np.percentile(values, 2.5, method="linear")
        ),
        "percentile_97_5": float(
            np.percentile(values, 97.5, method="linear")
        )
    }


def run_random_repetitions(
    predictions,
    repetitions=N_REPETITIONS,
    master_seed=MASTER_SEED,
    rate=ABSTENTION_RATE
):
    """Run repeated random abstention experiments."""

    seeds = create_run_seeds(
        master_seed,
        repetitions
    )

    run_records = []
    selection_records = []

    for run_number, seed in enumerate(seeds, start=1):

        decisions = apply_random_abstention(
            predictions,
            seed,
            rate
        )

        metrics = evaluate_abstention(decisions)

        record = {
            "run": run_number,
            "master_seed": master_seed,
            "spawn_key": ".".join(
                map(str, seed.spawn_key)
            ),
            "total_samples": metrics["total_samples"],
            "retained_samples": metrics["retained_samples"],
            "abstained_samples": metrics["abstained_samples"],
            "actual_coverage": metrics["actual_coverage"],
            "full_coverage_error_rate": (
                metrics["full_coverage_error_rate"]
            ),
            "selective_error_rate": (
                metrics["selective_error_rate"]
            ),
            "retained_errors": metrics[
                "retained_summary"
            ]["incorrect_predictions"],
            "referred_errors": metrics[
                "abstained_summary"
            ]["incorrect_predictions"],
            "absolute_error_reduction": (
                metrics["absolute_error_reduction"]
            ),
            "absolute_error_reduction_pp": (
                metrics["absolute_error_reduction_pp"]
            ),
            "relative_error_reduction": (
                metrics["relative_error_reduction"]
            ),
            "fraction_of_errors_referred": (
                metrics["fraction_of_errors_referred"]
            )
        }

        for label, stats in metrics[
            "class_coverage"
        ].items():
            record[f"coverage_{label}"] = stats["coverage"]

        run_records.append(record)

        selected_ids = decisions.loc[
            decisions["abstained"],
            "sample_id"
        ]

        for sample_id in selected_ids:
            selection_records.append({
                "run": run_number,
                "sample_id": int(sample_id)
            })

    runs = pd.DataFrame(run_records)

    selections = pd.DataFrame(
        selection_records,
        columns=["run", "sample_id"]
    )

    return runs, selections


def build_random_report(
    runs,
    confidence_metrics,
    master_seed=MASTER_SEED,
    rate=ABSTENTION_RATE
):
    """Aggregate random results and compare both policies."""

    if runs.empty:
        raise ValueError("No random experiments available.")

    fixed_columns = [
        "total_samples",
        "retained_samples",
        "abstained_samples",
        "actual_coverage",
        "full_coverage_error_rate"
    ]

    for column in fixed_columns:
        if runs[column].nunique(dropna=False) != 1:
            raise ValueError(
                f"Inconsistent random runs: {column}"
            )

    first = runs.iloc[0]

    total = int(first["total_samples"])
    retained = int(first["retained_samples"])
    abstained = int(first["abstained_samples"])

    full_error = float(
        first["full_coverage_error_rate"]
    )

    confidence_error = float(
        confidence_metrics["selective_error_rate"]
    )

    if (
        total != confidence_metrics["total_samples"]
        or retained != confidence_metrics["retained_samples"]
        or abstained != confidence_metrics["abstained_samples"]
    ):
        raise ValueError("Policies have different coverage.")

    if not np.isclose(
        full_error,
        confidence_metrics["full_coverage_error_rate"],
        atol=1e-12,
        rtol=0
    ):
        raise ValueError("Policies use different baselines.")

    error_stats = summarize_values(
        runs["selective_error_rate"]
    )

    mean_error = error_stats["mean"]

    difference = mean_error - confidence_error

    class_coverage = {}

    for column in runs.columns:
        if column.startswith("coverage_"):
            label = column.removeprefix("coverage_")

            values = runs[column].dropna()

            class_coverage[label] = (
                summarize_values(values)
                if not values.empty else None
            )

    total_errors = int(
        confidence_metrics["full_summary"][
            "incorrect_predictions"
        ]
    )

    expected_referred_errors = (
        abstained * total_errors / total
    )

    return {
        "policy": "random abstention",
        "repetitions": len(runs),
        "master_seed": master_seed,
        "random_generator": "PCG64",
        "seed_strategy": "SeedSequence.spawn",
        "numpy_version": np.__version__,
        "sampling": "uniform without replacement",
        "target_abstention_rate": rate,
        "total_samples": total,
        "retained_samples": retained,
        "abstained_samples": abstained,
        "actual_coverage": float(
            first["actual_coverage"]
        ),
        "full_coverage_error_rate": full_error,
        "selective_error_rate_statistics": error_stats,
        "standard_deviation_ddof": 1,
        "percentile_method": "linear",
        "percentile_interpretation": (
            "Descriptive empirical interval, "
            "not a generalization confidence interval."
        ),
        "referred_errors_statistics": summarize_values(
            runs["referred_errors"]
        ),
        "absolute_error_reduction_pp_statistics": (
            summarize_values(
                runs["absolute_error_reduction_pp"]
            )
        ),
        "class_coverage_statistics": class_coverage,
        "theoretical_expectation": {
            "selective_error_rate": full_error,
            "referred_errors": expected_referred_errors
        },
        "comparison": {
            "confidence_selective_error_rate": (
                confidence_error
            ),
            "random_mean_selective_error_rate": mean_error,
            "random_minus_confidence": difference,
            "random_minus_confidence_pp": difference * 100,
            "random_mean_minus_theoretical_pp": (
                (mean_error - full_error) * 100
            ),
            "random_runs_better_than_confidence": int(
                (runs["selective_error_rate"]
                 < confidence_error).sum()
            ),
            "random_runs_equal_to_confidence": int(
                (runs["retained_errors"]
                 == confidence_metrics["retained_summary"][
                     "incorrect_predictions"
                 ]).sum()
            ),
            "random_runs_worse_than_confidence": int(
                (runs["selective_error_rate"]
                 > confidence_error).sum()
            )
        }
    }