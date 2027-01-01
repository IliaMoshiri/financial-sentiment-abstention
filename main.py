import argparse
import json

from src.dataset import load_dataset
from src.validation import generate_dataset_report, save_report


def main():
    parser = argparse.ArgumentParser(
        description="Financial Sentiment Abstention"
    )

    parser.add_argument(
        "--dataset",
        default="data/Sentences_50Agree.txt"
    )

    args = parser.parse_args()

    data, invalid_records, total_lines = load_dataset(
        args.dataset
    )

    report = generate_dataset_report(
        data,
        invalid_records,
        total_lines,
        args.dataset
    )

    save_report(
        report,
        "results/dataset_report.json"
    )

    print(json.dumps(report, indent=4))
    print("\nReport saved to results/dataset_report.json")


if __name__ == "__main__":
    main()