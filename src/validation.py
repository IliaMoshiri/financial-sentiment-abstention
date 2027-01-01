import hashlib
import json
from pathlib import Path

from src.dataset import VALID_LABELS


def generate_dataset_report(data, invalid_records,
                            total_lines, file_path):
    """Generate descriptive statistics for raw data."""

    class_counts = {
        label: int((data["label"] == label).sum())
        for label in sorted(VALID_LABELS)
    }

    valid_count = len(data)

    class_percentages = {
        label: round(count / valid_count * 100, 4)
        if valid_count else 0.0
        for label, count in class_counts.items()
    }

    duplicate_count = int(
        data.duplicated(
            subset=["sentence", "label"]
        ).sum()
    )

    label_counts = data.groupby("sentence")["label"].nunique()
    conflicting_texts = int((label_counts > 1).sum())

    file_hash = hashlib.sha256(
        Path(file_path).read_bytes()
    ).hexdigest()

    report = {
        "dataset": "Financial PhraseBank",
        "version": "1.0",
        "configuration": "Sentences_50Agree",
        "file_name": Path(file_path).name,
        "sha256": file_hash,
        "encoding": "iso-8859-1",
        "total_raw_lines": total_lines,
        "valid_records": valid_count,
        "invalid_records": len(invalid_records),
        "class_distribution": class_counts,
        "class_percentages": class_percentages,
        "exact_duplicate_records": duplicate_count,
        "conflicting_label_texts": conflicting_texts,
        "invalid_record_details": invalid_records
    }

    return report


def save_report(report, output_path):
    """Save the validation report as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)