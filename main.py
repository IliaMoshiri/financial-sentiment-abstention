import argparse
import json
from pathlib import Path

import pandas as pd

from src.dataset import load_dataset
from src.validation import generate_dataset_report, save_report
from src.preprocessing import preprocess_dataset
from src.splitting import split_dataset, generate_split_report
from src.experiment import run_training
from src.abstention_experiment import run_confidence_abstention
from src.random_experiment import run_random_abstention
from src.final_experiment import run_final_experiment
from src.analysis_experiment import run_analysis
from src.final_validation import run_final_validation


def run_validation(dataset_path):
    data, invalid_records, total_lines = load_dataset(
        dataset_path
    )

    report = generate_dataset_report(
        data,
        invalid_records,
        total_lines,
        dataset_path
    )

    save_report(report, "results/dataset_report.json")

    return data, report


def run_preprocessing(data, dataset_report):
    cleaned, preprocessing_report = preprocess_dataset(data)

    preprocessing_report["raw_records"] = (
        dataset_report["total_raw_lines"]
    )

    preprocessing_report["invalid_at_loading"] = (
        dataset_report["invalid_records"]
    )

    preprocessing_report["invalid_line_numbers"] = [
        record["line_number"]
        for record in dataset_report["invalid_record_details"]
    ]

    preprocessing_report["total_removed_from_raw"] = (
        dataset_report["total_raw_lines"] - len(cleaned)
    )

    preprocessing_report["source_sha256"] = (
        dataset_report["sha256"]
    )

    splits = split_dataset(cleaned)

    split_report = generate_split_report(
        cleaned, splits
    )

    split_report["source_sha256"] = dataset_report["sha256"]

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned.to_csv(
        output_dir / "cleaned.csv",
        index=False,
        encoding="utf-8"
    )

    assignments = []

    for name, subset in splits.items():
        subset.to_csv(
            output_dir / f"{name}.csv",
            index=False,
            encoding="utf-8"
        )

        assignments.append(
            subset[["sample_id"]].assign(split=name)
        )

    split_ids = pd.concat(
        assignments,
        ignore_index=True
    ).sort_values("sample_id")

    split_ids.to_csv(
        "results/split_assignments.csv",
        index=False
    )

    save_report(
        preprocessing_report,
        "results/preprocessing_report.json"
    )

    save_report(
        split_report,
        "results/split_report.json"
    )

    print("\nPreprocessing Report:")
    print(json.dumps(preprocessing_report, indent=4))

    print("\nSplit Report:")
    print(json.dumps(split_report, indent=4))

    print("\nProcessed data saved to data/processed/")
    print("Reports saved to results/")


def main():
    parser = argparse.ArgumentParser(
        description="Financial Sentiment Abstention"
    )

    parser.add_argument(
        "--dataset",
        default="data/Sentences_50Agree.txt"
    )

    parser.add_argument(
        "--stage",
        choices=[
            "validate",
            "preprocess",
            "train",
            "confidence",
            "random",
            "test",
            "analysis",
            "verify"
        ],
        default="validate"
    )

    parser.add_argument(
        "--model",
        default="models/baseline_pipeline.joblib",
        help="Path to the frozen trained model"
    )

    args = parser.parse_args()

    if args.stage == "verify":
        status = run_final_validation()

        if status == "failed":
            raise SystemExit(1)

        return

    if args.stage == "analysis":
        run_analysis()
        return

    if args.stage == "test":
        if args.model is None:
            parser.error("--model is required for test evaluation")

        run_final_experiment(
            model_path=args.model,
            dataset_path=args.dataset
        )
        return

    if args.stage == "random":
        run_random_abstention()
        return

    if args.stage == "confidence":
        run_confidence_abstention()
        return

    if args.stage == "train":
        run_training()
        return

    data, report = run_validation(args.dataset)

    if args.stage == "validate":
        print(json.dumps(report, indent=4))
        print("\nReport saved to results/dataset_report.json")

    elif args.stage == "preprocess":
        run_preprocessing(data, report)


if __name__ == "__main__":
    main()