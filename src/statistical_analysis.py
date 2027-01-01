from numbers import Integral

from scipy.stats import hypergeom


def exact_hypergeometric_test(
    total_samples,
    total_errors,
    retained_samples,
    retained_errors
):
    """One-sided exact test against uniform random retention."""

    values = (
        total_samples,
        total_errors,
        retained_samples,
        retained_errors
    )

    if not all(isinstance(v, Integral) for v in values):
        raise ValueError("Counts must be integers.")

    N, E, n, k = map(int, values)

    if N <= 0:
        raise ValueError("Population must be positive.")

    if not 0 <= E <= N:
        raise ValueError("Invalid total errors.")

    if not 0 < n <= N:
        raise ValueError("Invalid retained sample count.")

    lower = max(0, n - (N - E))
    upper = min(E, n)

    if not lower <= k <= upper:
        raise ValueError("Impossible retained error count.")

    p_value = float(
        hypergeom.cdf(k, N, E, n)
    )

    expected_errors = n * E / N

    return {
        "test": "one-sided exact hypergeometric test",
        "alternative": "less",
        "null_hypothesis": (
            "Retained samples follow uniform random "
            "selection without replacement."
        ),
        "alternative_hypothesis": (
            "Confidence-based retention produces "
            "fewer errors than expected under random selection."
        ),
        "parameters": {
            "N": N,
            "E": E,
            "n": n,
            "k": k
        },
        "support": {
            "minimum": lower,
            "maximum": upper
        },
        "expected_retained_errors": expected_errors,
        "observed_retained_errors": k,
        "expected_selective_error_rate": E / N,
        "observed_selective_error_rate": k / n,
        "p_value": p_value,
        "interpretation_scope": (
            "Conditional comparison against random selection "
            "on a fixed set of model predictions. "
            "Not evidence of generalization to other datasets "
            "or models."
        )
    }


def build_statistical_report(
    confidence_metrics,
    random_metrics
):
    """Combine effect size and exact statistical test."""

    for key in (
        "total_samples",
        "retained_samples",
        "abstained_samples"
    ):
        if confidence_metrics[key] != random_metrics[key]:
            raise ValueError("Policies have different coverage.")

    if (
        confidence_metrics["full_coverage_error_rate"]
        != random_metrics["full_coverage_error_rate"]
    ):
        raise ValueError("Policies have different baselines.")

    N = confidence_metrics["total_samples"]

    E = confidence_metrics[
        "full_summary"
    ]["incorrect_predictions"]

    n = confidence_metrics["retained_samples"]

    k = confidence_metrics[
        "retained_summary"
    ]["incorrect_predictions"]

    confidence_error = confidence_metrics[
        "selective_error_rate"
    ]

    random_error = random_metrics[
        "selective_error_rate_statistics"
    ]["mean"]

    difference = random_error - confidence_error

    return {
        "primary_effect": {
            "metric": "random mean error minus confidence error",
            "random_mean_error_rate": random_error,
            "confidence_error_rate": confidence_error,
            "difference": difference,
            "difference_pp": difference * 100,
            "relative_reduction_vs_random": (
                difference / random_error
                if random_error > 0 else None
            )
        },
        "exact_test": exact_hypergeometric_test(
            N, E, n, k
        )
    }