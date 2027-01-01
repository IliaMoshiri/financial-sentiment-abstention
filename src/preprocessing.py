from src.dataset import VALID_LABELS


def normalize_whitespace(text):
    """Normalize whitespace without removing information."""
    return " ".join(text.split())


def get_class_distribution(data):
    return {
        label: int((data["label"] == label).sum())
        for label in sorted(VALID_LABELS)
    }


def preprocess_dataset(data):
    """Normalize text and remove conflicting and duplicate records."""

    cleaned = data.copy()
    cleaned = cleaned.sort_values("sample_id").reset_index(drop=True)

    before_distribution = get_class_distribution(cleaned)

    normalized = cleaned["sentence"].map(normalize_whitespace)

    normalized_count = int(
        (cleaned["sentence"] != normalized).sum()
    )

    cleaned["sentence"] = normalized

    # Identify invalid records
    invalid_mask = (
        cleaned["sentence"].eq("")
        | ~cleaned["label"].isin(VALID_LABELS)
    )

    invalid_ids = cleaned.loc[
        invalid_mask, "sample_id"
    ].tolist()

    cleaned = cleaned.loc[~invalid_mask].copy()

    # Remove all records with conflicting labels
    label_counts = cleaned.groupby("sentence")["label"].nunique()

    conflicting_texts = label_counts[
        label_counts > 1
    ].index

    conflict_mask = cleaned["sentence"].isin(
        conflicting_texts
    )

    conflict_ids = cleaned.loc[
        conflict_mask, "sample_id"
    ].tolist()

    cleaned = cleaned.loc[~conflict_mask].copy()

    # Keep the first occurrence of each remaining sentence
    duplicate_mask = cleaned.duplicated(
        subset=["sentence"],
        keep="first"
    )

    duplicate_ids = cleaned.loc[
        duplicate_mask, "sample_id"
    ].tolist()

    cleaned = cleaned.loc[~duplicate_mask].copy()

    cleaned = cleaned.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    report = {
        "input_records": len(data),
        "output_records": len(cleaned),
        "normalized_records": normalized_count,
        "removed_records": len(data) - len(cleaned),
        "removed_invalid_records": len(invalid_ids),
        "removed_conflicting_records": len(conflict_ids),
        "conflicting_unique_texts": len(conflicting_texts),
        "removed_duplicate_records": len(duplicate_ids),
        "class_distribution_before": before_distribution,
        "class_distribution_after": get_class_distribution(cleaned),
        "removed_sample_ids": {
            "invalid": [int(i) for i in invalid_ids],
            "conflicting": [int(i) for i in conflict_ids],
            "duplicate": [int(i) for i in duplicate_ids]
        }
    }

    return cleaned, report