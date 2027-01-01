from pathlib import Path

import pandas as pd


VALID_LABELS = {"positive", "negative", "neutral"}


def load_dataset(file_path):
    """Load raw records without modifying sentence text."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records = []
    invalid_records = []
    total_lines = 0

    with path.open("r", encoding="iso-8859-1") as file:
        for line_number, line in enumerate(file, start=1):
            total_lines += 1
            raw_line = line.rstrip("\r\n")

            if not raw_line.strip():
                invalid_records.append({
                    "line_number": line_number,
                    "reason": "Empty line"
                })
                continue

            if "@" not in raw_line:
                invalid_records.append({
                    "line_number": line_number,
                    "reason": "Missing separator"
                })
                continue

            sentence, label = raw_line.rsplit("@", 1)

            if not sentence.strip():
                invalid_records.append({
                    "line_number": line_number,
                    "reason": "Empty sentence"
                })
                continue

            if label not in VALID_LABELS:
                invalid_records.append({
                    "line_number": line_number,
                    "reason": "Invalid label"
                })
                continue

            records.append({
                "sample_id": line_number,
                "sentence": sentence,
                "label": label
            })

    data = pd.DataFrame(
        records,
        columns=["sample_id", "sentence", "label"]
    )

    return data, invalid_records, total_lines