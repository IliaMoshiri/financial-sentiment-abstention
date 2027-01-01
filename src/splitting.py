from sklearn.model_selection import train_test_split

from src.preprocessing import get_class_distribution


RANDOM_STATE = 42


def split_dataset(data):
    """Create reproducible stratified train/validation/test sets."""

    data = data.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    train, temporary = train_test_split(
        data,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=data["label"]
    )

    validation, test = train_test_split(
        temporary,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=temporary["label"]
    )

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    return {
        name: subset.sort_values(
            "sample_id"
        ).reset_index(drop=True)
        for name, subset in splits.items()
    }


def validate_splits(data, splits):
    """Verify sample coverage and absence of overlap."""

    train_ids = set(splits["train"]["sample_id"])
    validation_ids = set(splits["validation"]["sample_id"])
    test_ids = set(splits["test"]["sample_id"])

    no_id_overlap = (
        train_ids.isdisjoint(validation_ids)
        and train_ids.isdisjoint(test_ids)
        and validation_ids.isdisjoint(test_ids)
    )

    all_ids = train_ids | validation_ids | test_ids

    complete_coverage = (
        all_ids == set(data["sample_id"])
        and sum(len(s) for s in splits.values()) == len(data)
        and data["sample_id"].is_unique
    )

    train_texts = set(splits["train"]["sentence"])
    validation_texts = set(splits["validation"]["sentence"])
    test_texts = set(splits["test"]["sentence"])

    no_text_overlap = (
        train_texts.isdisjoint(validation_texts)
        and train_texts.isdisjoint(test_texts)
        and validation_texts.isdisjoint(test_texts)
    )

    checks = {
        "no_sample_id_overlap": no_id_overlap,
        "complete_sample_coverage": complete_coverage,
        "no_sentence_overlap": no_text_overlap
    }

    if not all(checks.values()):
        raise ValueError(f"Split validation failed: {checks}")

    return checks


def generate_split_report(data, splits):
    """Generate statistics and validation checks."""

    report = {
        "random_state": RANDOM_STATE,
        "method": "two-stage stratified split",
        "total_records": len(data),
        "target_ratios": {
            "train": 0.6,
            "validation": 0.2,
            "test": 0.2
        },
        "splits": {},
        "validation_checks": validate_splits(data, splits)
    }

    for name, subset in splits.items():
        counts = get_class_distribution(subset)

        report["splits"][name] = {
            "records": len(subset),
            "percentage": round(
                len(subset) / len(data) * 100, 4
            ),
            "class_distribution": counts,
            "class_percentages": {
                label: round(count / len(subset) * 100, 4)
                for label, count in counts.items()
            }
        }

    return report