import json
import math
import subprocess
import sys
import tempfile

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.image as mpimg

from src.experiment import file_sha256
from src.validation import save_report
from src.test_integrity import load_verified_inputs, read_json
from src.analysis_integrity import (
    load_analysis_inputs,
    compare_reports
)
from src.abstention import apply_confidence_abstention
from src.random_evaluation import run_random_repetitions
from src.risk_coverage import calculate_risk_coverage
from src.error_analysis import (
    ERROR_CATEGORIES,
    extract_high_confidence_errors,
    summarize_error_analysis
)
from src.analysis_experiment import (
    build_quantitative_summary,
    validate_risk_coverage
)
from src.visualization import generate_all_figures


RESULTS = Path("results")
FIGURES = Path("figures")

FIGURE_NAMES = (
    "error_rate_comparison",
    "risk_coverage_curve",
    "random_error_distribution",
    "class_coverage",
    "confusion_matrices",
    "confidence_distribution"
)


class ValidationWarning(Exception):
    pass


def read_csv(path):
    return pd.read_csv(
        path,
        keep_default_na=False,
        float_precision="round_trip"
    )


def compare_frames(actual, expected):
    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=0,
        atol=1e-12
    )


def verify_structure():
    required = [
        "main.py",
        "README.md",
        "requirements.txt",
        ".gitignore",
        "data/README.md",
        "data/Sentences_50Agree.txt",
        "data/processed/cleaned.csv",
        "data/processed/train.csv",
        "data/processed/validation.csv",
        "data/processed/test.csv",
        "models/baseline_pipeline.joblib",
        "docs/research_protocol.md",
        "docs/AI-Prompts.md"
    ]

    modules = [
        "dataset",
        "validation",
        "preprocessing",
        "splitting",
        "model",
        "evaluation",
        "experiment",
        "abstention",
        "selective_evaluation",
        "abstention_experiment",
        "random_abstention",
        "random_evaluation",
        "random_experiment",
        "test_integrity",
        "test_predictions",
        "statistical_analysis",
        "final_experiment",
        "analysis_integrity",
        "risk_coverage",
        "error_analysis",
        "visualization",
        "analysis_experiment",
        "final_validation"
    ]

    required.extend(
        f"src/{module}.py" for module in modules
    )

    result_files = [
        "dataset_report.json",
        "preprocessing_report.json",
        "split_report.json",
        "split_assignments.csv",
        "model_report.json",
        "validation_predictions.csv",
        "validation_metrics.json",
        "validation_confidence_decisions.csv",
        "validation_confidence_metrics.json",
        "validation_random_runs.csv",
        "validation_random_selections.csv",
        "validation_random_metrics.json",
        "test_integrity_report.json",
        "test_predictions.csv",
        "test_full_metrics.json",
        "test_confidence_decisions.csv",
        "test_confidence_metrics.json",
        "test_random_runs.csv",
        "test_random_selections.csv",
        "test_random_metrics.json",
        "test_statistical_report.json",
        "test_comparison.csv",
        "risk_coverage.csv",
        "high_confidence_errors.csv",
        "error_analysis_report.json",
        "error_reviews/ilia_review.csv",
        "error_reviews/behdad_review.csv"
    ]

    required.extend(
        f"results/{name}" for name in result_files
    )

    for name in FIGURE_NAMES:
        for extension in ("png", "pdf"):
            required.append(
                f"figures/{name}.{extension}"
            )

    missing = [
        path for path in required
        if not Path(path).is_file()
    ]

    if missing:
        raise ValueError(
            "Missing files: " + ", ".join(missing)
        )

    empty = [
        path for path in required
        if Path(path).stat().st_size == 0
    ]

    if empty:
        raise ValueError(
            "Empty files: " + ", ".join(empty)
        )

    return {
        "required_files_checked": len(required),
        "missing_files": [],
        "empty_files": []
    }


def verify_frozen_inputs():
    model_path = Path("models/baseline_pipeline.joblib")
    dataset_path = Path("data/Sentences_50Agree.txt")

    saved = read_json(
        RESULTS / "test_integrity_report.json"
    )

    model, test_data, current = load_verified_inputs(
        model_path,
        dataset_path
    )

    hash_fields = [
        key for key in saved
        if key.endswith("_sha256")
    ]

    if not hash_fields:
        raise ValueError("No recorded integrity hashes.")

    for key in hash_fields:
        if current.get(key) != saved[key]:
            raise ValueError(f"Hash mismatch: {key}")

    if not all(current["checks"].values()):
        raise ValueError("Input integrity check failed.")

    if len(test_data) != 968:
        raise ValueError("Unexpected test sample count.")

    del model

    return {
        "verified_hashes": hash_fields,
        "test_samples": len(test_data),
        "checks": current["checks"],
        "model_retrained": False,
        "test_predictions_regenerated": False
    }


def verify_confidence_reproducibility(data):
    reproduced = apply_confidence_abstention(
        data["predictions"],
        rate=0.2
    )

    expected = data["decisions"]

    compare_frames(
        reproduced.sort_values("sample_id"),
        expected.sort_values("sample_id")
    )

    return {
        "total_samples": len(reproduced),
        "abstained_samples": int(
            reproduced["abstained"].sum()
        ),
        "retained_samples": int(
            reproduced["retained"].sum()
        ),
        "identical_decisions": True
    }


def verify_random_reproducibility(data):
    runs, selections = run_random_repetitions(
        data["predictions"],
        repetitions=100,
        master_seed=42,
        rate=0.2
    )

    expected_runs = data["random_runs"].copy()

    runs["spawn_key"] = runs["spawn_key"].astype(str)
    expected_runs["spawn_key"] = expected_runs["spawn_key"].astype(str)

    compare_frames(
        runs.sort_values("run"),
        expected_runs.sort_values("run")
    )

    compare_frames(
        selections.sort_values(["run", "sample_id"]),
        data["random_selections"].sort_values(
            ["run", "sample_id"]
        )
    )

    return {
        "repetitions": len(runs),
        "selection_records": len(selections),
        "master_seed": 42,
        "identical_runs": True,
        "identical_selections": True
    }


def independent_hypergeometric(N, E, n, k):
    """Compute the exact lower-tail probability."""

    if not all(
        isinstance(value, int)
        for value in (N, E, n, k)
    ):
        raise ValueError("Parameters must be integers.")

    if N <= 0 or not 0 <= E <= N:
        raise ValueError("Invalid population.")

    if not 0 < n <= N:
        raise ValueError("Invalid retained sample count.")

    lower = max(0, n - (N - E))
    upper = min(E, n)

    if not lower <= k <= upper:
        raise ValueError("Invalid observed error count.")

    numerator = sum(
        math.comb(E, i)
        * math.comb(N - E, n - i)
        for i in range(lower, k + 1)
    )

    denominator = math.comb(N, n)

    return float(Fraction(numerator, denominator))


def verify_statistics(data):
    confidence = data["confidence"]
    random = data["random"]
    report = data["statistics"]

    N = confidence["total_samples"]

    E = confidence[
        "full_summary"
    ]["incorrect_predictions"]

    n = confidence["retained_samples"]

    k = confidence[
        "retained_summary"
    ]["incorrect_predictions"]

    p_value = independent_hypergeometric(
        N, E, n, k
    )

    saved_p = report["exact_test"]["p_value"]

    if not math.isclose(
        p_value,
        saved_p,
        rel_tol=1e-10,
        abs_tol=0
    ):
        raise ValueError("Exact p-value mismatch.")

    full_error = E / N
    confidence_error = k / n

    random_mean = float(
        data["random_runs"][
            "selective_error_rate"
        ].mean()
    )

    effect = random_mean - confidence_error

    np.testing.assert_allclose(
        [
            full_error,
            confidence_error,
            random_mean,
            effect
        ],
        [
            data["full"]["error_rate"],
            confidence["selective_error_rate"],
            random["selective_error_rate_statistics"]["mean"],
            report["primary_effect"]["difference"]
        ],
        rtol=0,
        atol=1e-12
    )

    return {
        "N": N,
        "E": E,
        "n": n,
        "k": k,
        "independent_p_value": p_value,
        "saved_p_value": saved_p,
        "primary_effect_pp": effect * 100,
        "statistics_verified": True
    }


def verify_comparison_table(data):
    table = read_csv(
        RESULTS / "test_comparison.csv"
    )

    confidence = data["confidence"]
    full = data["full"]

    random_error = data["random"][
        "selective_error_rate_statistics"
    ]["mean"]

    expected = pd.DataFrame([
        {
            "policy": "full coverage",
            "coverage": 1.0,
            "error_rate": full["error_rate"],
            "accuracy": full["accuracy"]
        },
        {
            "policy": "confidence-based abstention",
            "coverage": confidence["actual_coverage"],
            "error_rate": confidence["selective_error_rate"],
            "accuracy": (
                1 - confidence["selective_error_rate"]
            )
        },
        {
            "policy": "random abstention mean",
            "coverage": confidence["actual_coverage"],
            "error_rate": random_error,
            "accuracy": 1 - random_error
        }
    ])

    compare_frames(
        table.sort_values("policy"),
        expected.sort_values("policy")
    )

    return {"comparison_rows_verified": len(table)}


def verify_risk_coverage(data):
    reproduced = calculate_risk_coverage(
        data["predictions"]
    )

    saved = read_csv(
        RESULTS / "risk_coverage.csv"
    )

    compare_frames(reproduced, saved)

    validate_risk_coverage(reproduced, data)

    return {
        "coverage_points": len(saved),
        "primary_operating_point_verified": True,
        "identical_results": True
    }


def verify_figures(data):
    risk = read_csv(
        RESULTS / "risk_coverage.csv"
    )

    verified = []
    pixel_differences = []

    with tempfile.TemporaryDirectory() as directory:
        temporary = Path(directory)

        generate_all_figures(
            data,
            risk,
            temporary
        )

        for name in FIGURE_NAMES:
            original_png = FIGURES / f"{name}.png"
            reproduced_png = temporary / f"{name}.png"

            original_image = mpimg.imread(original_png)
            reproduced_image = mpimg.imread(
                reproduced_png
            )

            if (
                original_image.shape
                != reproduced_image.shape
                or not np.array_equal(
                    original_image,
                    reproduced_image
                )
            ):
                pixel_differences.append(name)

            original_pdf = FIGURES / f"{name}.pdf"

            with original_pdf.open("rb") as file:
                if file.read(5) != b"%PDF-":
                    raise ValueError(
                        f"Invalid PDF: {original_pdf}"
                    )

            verified.append(name)

    if pixel_differences:
        raise ValidationWarning(
            "PNG rendering differs for: "
            + ", ".join(pixel_differences)
            + ". Visual inspection is required."
        )

    return {
        "figure_pairs_checked": len(verified),
        "png_pixel_comparison": "identical",
        "pdf_signature_check": "passed",
        "original_figures_modified": False,
        "pdf_visual_equivalence_verified": False
    }


def verify_high_confidence_errors(data):
    test_data = read_csv(
        "data/processed/test.csv"
    )

    reproduced = extract_high_confidence_errors(
        data["decisions"],
        test_data
    )

    saved = read_csv(
        RESULTS / "high_confidence_errors.csv"
    )

    compare_frames(reproduced, saved)

    report = read_json(
        RESULTS / "error_analysis_report.json"
    )

    recomputed = summarize_error_analysis(
        data["predictions"],
        reproduced
    )

    # Review status can change after human review.
    for key in (
        "human_review_status",
        "verified_qualitative_findings"
    ):
        recomputed.pop(key, None)

    compare_reports(recomputed, report)

    compare_reports(
        build_quantitative_summary(data),
        report["quantitative_analysis"]
    )

    if (
        report["predictions_sha256"]
        != data["predictions_sha256"]
    ):
        raise ValueError("Error analysis hash mismatch.")

    if report["test_sha256"] != file_sha256(
        "data/processed/test.csv"
    ):
        raise ValueError("Error analysis test hash mismatch.")

    return {
        "selected_errors": len(saved),
        "identical_extracted_samples": True,
        "quantitative_summary_verified": True
    }


def verify_review_file(review, errors):
    """Validate review content without claiming authorship."""

    required_columns = [
        "primary_category",
        "secondary_category",
        "evidence_from_text",
        "researcher_explanation",
        "review_certainty",
        "review_status"
    ]

    missing = [
        column for column in required_columns
        if column not in review.columns
    ]

    if missing:
        raise ValueError(
            "Missing review columns: " + ", ".join(missing)
        )

    if not review["sample_id"].is_unique:
        raise ValueError("Duplicate review sample IDs.")

    actual = review[errors.columns].sort_values(
        "sample_id"
    ).reset_index(drop=True)

    expected = errors.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    probability_columns = [
        column for column in errors.columns
        if column.startswith("prob_")
        or column == "confidence"
    ]

    other_columns = [
        column for column in errors.columns
        if column not in probability_columns
    ]

    compare_frames(
        actual[other_columns],
        expected[other_columns]
    )

    np.testing.assert_allclose(
        actual[probability_columns].to_numpy(dtype=float),
        expected[probability_columns].to_numpy(dtype=float),
        rtol=0,
        atol=1e-9,
        equal_nan=False
    )

    if not review["primary_category"].isin(
        ERROR_CATEGORIES
    ).all():
        raise ValueError("Invalid primary error category.")

    valid_secondary = set(ERROR_CATEGORIES) | {""}

    if not review["secondary_category"].isin(
        valid_secondary
    ).all():
        raise ValueError("Invalid secondary error category.")

    for column in (
        "evidence_from_text",
        "researcher_explanation"
    ):
        if review[column].astype(str).str.strip().eq("").any():
            raise ValueError(
                f"Incomplete review column: {column}"
            )

    if not review["review_certainty"].isin(
        ["high", "medium", "low"]
    ).all():
        raise ValueError("Invalid review certainty.")

    valid_statuses = {
        "completed",
        "ai_draft_pending_human_review"
    }

    if not review["review_status"].isin(
        valid_statuses
    ).all():
        raise ValueError("Invalid review status.")

    pending = int(
        review["review_status"].ne("completed").sum()
    )

    return {
        "samples": len(review),
        "completed": len(review) - pending,
        "pending": pending
    }


def verify_qualitative_reviews():
    errors = read_csv(
        RESULTS / "high_confidence_errors.csv"
    )

    reports = {}

    for researcher in ("ilia", "behdad"):
        review = read_csv(
            RESULTS / "error_reviews"
            / f"{researcher}_review.csv"
        )

        reports[researcher] = verify_review_file(
            review,
            errors
        )

    if any(
        report["pending"] > 0
        for report in reports.values()
    ):
        raise ValidationWarning(
            "One or more qualitative reviews are pending."
        )

    return {
        "researcher_reviews": reports,
        "review_type": "AI-assisted human-reviewed analysis",
        "independent_human_coding_claimed": False,
        "human_authorship_verified_by_code": False
    }


def verify_ai_documentation():
    text = Path(
        "docs/AI-Prompts.md"
    ).read_text(encoding="utf-8-sig")

    if "Prompt 09" not in text:
        raise ValueError("Prompt 09 documentation missing.")

    section = text.split("Prompt 09", 1)[1]
    section = section.split("## Prompt 10", 1)[0]

    required_phrases = [
        "بازبینی انسانی",
        "نه دو",
        "هوش مصنوعی"
    ]

    missing = [
        phrase for phrase in required_phrases
        if phrase not in section
    ]

    if missing:
        raise ValidationWarning(
            "AI review disclosure requires manual inspection."
        )

    return {
        "prompt_09_present": True,
        "ai_assistance_disclosed": True,
        "human_review_disclosed": True,
        "manual_documentation_review_required": True
    }


def verify_unit_tests():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v"
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    output = result.stdout + "\n" + result.stderr

    if result.returncode != 0:
        raise ValueError(
            "Unit tests failed:\n" + output
        )

    summary = [
        line.strip()
        for line in output.splitlines()
        if line.startswith("Ran ")
        or line.strip() == "OK"
    ]

    return {
        "return_code": result.returncode,
        "summary": summary
    }


def snapshot_protected_files():
    """Record hashes of existing research artifacts."""

    files = []

    for directory in (
        Path("data"),
        Path("models"),
        RESULTS,
        FIGURES
    ):
        if directory.exists():
            files.extend(
                path for path in directory.rglob("*")
                if path.is_file()
                and path.name != "final_validation_report.json"
            )

    return {
        path.as_posix(): file_sha256(path)
        for path in sorted(files)
    }


def run_check(name, function, checks):
    try:
        details = function()

        checks[name] = {
            "status": "passed",
            "details": details
        }

    except ValidationWarning as error:
        checks[name] = {
            "status": "warning",
            "message": str(error)
        }

    except Exception as error:
        checks[name] = {
            "status": "failed",
            "error_type": type(error).__name__,
            "message": str(error)
        }

    print(
        f"[{checks[name]['status'].upper()}] {name}"
    )


def run_final_validation():
    checks = {}
    before = snapshot_protected_files()

    print("\nFinal Project Validation")
    print("-" * 50)

    run_check(
        "project_structure",
        verify_structure,
        checks
    )

    run_check(
        "frozen_inputs_and_data_leakage",
        verify_frozen_inputs,
        checks
    )

    data = None

    try:
        data = load_analysis_inputs()

        checks["saved_test_results"] = {
            "status": "passed",
            "details": data["checks"]
        }

        print("[PASSED] saved_test_results")

    except Exception as error:
        checks["saved_test_results"] = {
            "status": "failed",
            "error_type": type(error).__name__,
            "message": str(error)
        }

        print("[FAILED] saved_test_results")

    dependent_checks = {
        "confidence_reproducibility":
            verify_confidence_reproducibility,
        "random_reproducibility":
            verify_random_reproducibility,
        "statistical_verification":
            verify_statistics,
        "comparison_table":
            verify_comparison_table,
        "risk_coverage":
            verify_risk_coverage,
        "scientific_figures":
            verify_figures,
        "high_confidence_errors":
            verify_high_confidence_errors
    }

    for name, function in dependent_checks.items():
        if data is None:
            checks[name] = {
                "status": "failed",
                "message": (
                    "Skipped because saved results "
                    "could not be verified."
                )
            }

            print(f"[FAILED] {name} (dependency)")

        else:
            run_check(
                name,
                lambda function=function: function(data),
                checks
            )

    run_check(
        "qualitative_reviews",
        verify_qualitative_reviews,
        checks
    )

    run_check(
        "ai_documentation",
        verify_ai_documentation,
        checks
    )

    run_check(
        "unit_tests",
        verify_unit_tests,
        checks
    )

    after = snapshot_protected_files()

    unchanged = before == after

    changed_files = sorted(
        path for path in set(before) | set(after)
        if before.get(path) != after.get(path)
    )

    checks["research_artifacts_unchanged"] = {
        "status": "passed" if unchanged else "failed",
        "files_checked": len(before),
        "changed_files": changed_files
    }

    print(
        f"[{checks['research_artifacts_unchanged']['status'].upper()}] "
        "research_artifacts_unchanged"
    )

    counts = {
        status: sum(
            check["status"] == status
            for check in checks.values()
        )
        for status in ("passed", "failed", "warning")
    }

    if counts["failed"]:
        overall = "failed"

    elif counts["warning"]:
        overall = "passed_with_warnings"

    else:
        overall = "passed"

    report = {
        "overall_status": overall,
        "summary": counts,
        "checks": checks,
        "protected_artifact_hashes": after,
        "limitations": [
            "Reproducibility is conditional on saved predictions.",
            "The original model was not retrained.",
            "Test predictions were not regenerated.",
            "No historical model hash exists from initial training.",
            "Exact text overlap checks cannot rule out semantic duplicates.",
            "PDF checks do not establish visual equivalence.",
            "Human review authorship cannot be verified programmatically.",
            "Qualitative reviews were AI-assisted.",
            "Statistical results do not establish external generalization."
        ]
    }

    save_report(
        report,
        RESULTS / "final_validation_report.json"
    )

    print("\nValidation Summary")
    print("-" * 50)
    print(json.dumps(counts, indent=4))
    print(f"Overall status: {overall}")
    print("Report: results/final_validation_report.json")

    return overall