import math

import numpy as np


ABSTENTION_RATE = 0.2


def get_abstention_count(total_samples, rate=ABSTENTION_RATE):
    """Calculate the number of samples to abstain on."""

    if total_samples <= 0:
        raise ValueError("The dataset must not be empty.")

    if not 0 <= rate < 1:
        raise ValueError("Abstention rate must be in [0, 1).")

    return math.floor(rate * total_samples)


def select_low_confidence_samples(
    candidates,
    rate=ABSTENTION_RATE
):
    """Select samples using confidence and sample ID only."""

    required_columns = {"sample_id", "confidence"}

    if not required_columns.issubset(candidates.columns):
        raise ValueError("Missing required selection columns.")

    if candidates["sample_id"].isna().any():
        raise ValueError("Missing sample IDs.")

    if not candidates["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs detected.")

    confidence = candidates["confidence"].to_numpy(
        dtype=float
    )

    if not np.isfinite(confidence).all():
        raise ValueError("Invalid confidence values.")

    if not ((confidence >= 0) & (confidence <= 1)).all():
        raise ValueError("Confidence must be between 0 and 1.")

    count = get_abstention_count(
        len(candidates),
        rate
    )

    ranked = candidates[
        ["sample_id", "confidence"]
    ].sort_values(
        ["confidence", "sample_id"],
        ascending=[True, True]
    )

    return ranked.head(count)["sample_id"].tolist()


def apply_confidence_abstention(
    predictions,
    rate=ABSTENTION_RATE
):
    """Mark selected predictions as abstained."""

    candidates = predictions[
        ["sample_id", "confidence"]
    ]

    abstained_ids = select_low_confidence_samples(
        candidates,
        rate
    )

    decisions = predictions.copy()

    decisions["abstained"] = decisions[
        "sample_id"
    ].isin(abstained_ids)

    decisions["retained"] = ~decisions["abstained"]

    return decisions.sort_values(
        "sample_id"
    ).reset_index(drop=True)