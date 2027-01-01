import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.dataset import load_dataset
from src.preprocessing import preprocess_dataset
from src.splitting import split_dataset, validate_splits
from src.experiment import file_sha256


DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

EXPECTED_COUNTS = {
    "train": 2901,
    "validation": 967,
    "test": 968
}

EXPECTED_CLASSES = {
    "negative", "neutral", "positive"
}


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def read_split(name):
    return pd.read_csv(
        DATA_DIR / f"{name}.csv",
        keep_default_na=False
    ).sort_values("sample_id").reset_index(drop=True)


def validate_assignment_ids(splits, assignments):
    """Check saved split membership and disjoint IDs."""

    actual = []

    for name, subset in splits.items():
        if not subset["sample_id"].is_unique:
            raise ValueError(f"Duplicate IDs in {name}.")

        actual.append(
            subset[["sample_id"]].assign(split=name)
        )

    actual = pd.concat(
        actual, ignore_index=True
    ).sort_values("sample_id").reset_index(drop=True)

    expected = assignments[
        ["sample_id", "split"]
    ].sort_values("sample_id").reset_index(drop=True)

    if not actual["sample_id"].is_unique:
        raise ValueError("Overlapping split IDs.")

    pd.testing.assert_frame_equal(actual, expected)


def validate_model_configuration(model, report):
    """Check fitted model configuration."""

    vectorizer, classifier = [
        estimator for _, estimator in model.steps
    ]

    expected_tfidf = {
        "ngram_range": (1, 2),
        "lowercase": True,
        "norm": "l2",
        "use_idf": True,
        "smooth_idf": True,
        "sublinear_tf": False
    }

    params = vectorizer.get_params()

    for name, expected in expected_tfidf.items():
        if params[name] != expected:
            raise ValueError(
                f"Unexpected TF-IDF parameter: {name}"
            )

    params = classifier.get_params()

    expected_classifier = {
        "max_iter": 2000,
        "solver": "lbfgs",
        "class_weight": None
    }

    for name, expected in expected_classifier.items():
        if params[name] != expected:
            raise ValueError(
                f"Unexpected classifier parameter: {name}"
            )

    if "alpha" in params:
        if params["alpha"] != 1.0:
            raise ValueError("Unexpected alpha.")

        if params.get("l1_ratio") != 0.0:
            raise ValueError("Expected L2 regularization.")

    else:
        if params["C"] != 1.0:
            raise ValueError("Unexpected C.")

        if params.get("penalty") not in ("l2", "deprecated"):
            raise ValueError("Expected L2 regularization.")

        if (
            params.get("penalty") == "deprecated"
            and params.get("l1_ratio") != 0.0
        ):
            raise ValueError("Expected L2 regularization.")

    if set(classifier.classes_) != EXPECTED_CLASSES:
        raise ValueError("Unexpected model classes.")

    if len(vectorizer.vocabulary_) != report["number_of_features"]:
        raise ValueError("Feature count mismatch.")

    if classifier.coef_.shape[1] != len(vectorizer.vocabulary_):
        raise ValueError("Model feature dimensions mismatch.")

    if report["effective_C"] != 1.0:
        raise ValueError("Unexpected reported C.")

    return True


def verify_validation_predictions(model, validation):
    """Verify saved model against previous predictions."""

    path = RESULTS_DIR / "validation_predictions.csv"

    previous = pd.read_csv(
        path, keep_default_na=False
    ).sort_values("sample_id").reset_index(drop=True)

    np.testing.assert_array_equal(
        validation["sample_id"],
        previous["sample_id"]
    )

    np.testing.assert_array_equal(
        validation["label"],
        previous["true_label"]
    )

    probabilities = model.predict_proba(
        validation["sentence"]
    )

    predicted = model.predict(
        validation["sentence"]
    )

    np.testing.assert_array_equal(
        predicted,
        previous["predicted_label"]
    )

    for index, label in enumerate(model.classes_):
        np.testing.assert_allclose(
            probabilities[:, index],
            previous[f"prob_{label}"],
            rtol=0,
            atol=1e-12
        )

    np.testing.assert_allclose(
        probabilities.max(axis=1),
        previous["confidence"],
        rtol=0,
        atol=1e-12
    )

    return file_sha256(path)


def load_verified_inputs(model_path, dataset_path):
    """Verify experiment inputs before test inference."""

    model_path = Path(model_path)
    dataset_path = Path(dataset_path)

    report = read_json(
        RESULTS_DIR / "model_report.json"
    )

    split_report = read_json(
        RESULTS_DIR / "split_report.json"
    )

    confidence_report = read_json(
        RESULTS_DIR / "validation_confidence_metrics.json"
    )

    random_report = read_json(
        RESULTS_DIR / "validation_random_metrics.json"
    )

    if file_sha256(dataset_path) != split_report["source_sha256"]:
        raise ValueError("Raw dataset hash mismatch.")

    if split_report["random_state"] != 42:
        raise ValueError("Unexpected split seed.")

    if report["training_samples"] != 2901:
        raise ValueError("Unexpected training size.")

    if report["validation_samples"] != 967:
        raise ValueError("Unexpected validation size.")

    for name in ("train", "validation"):
        path = DATA_DIR / f"{name}.csv"

        if file_sha256(path) != report[f"{name}_sha256"]:
            raise ValueError(f"{name} hash mismatch.")

    splits = {
        name: read_split(name)
        for name in EXPECTED_COUNTS
    }

    for name, count in EXPECTED_COUNTS.items():
        if len(splits[name]) != count:
            raise ValueError(f"Unexpected {name} size.")

    assignments = pd.read_csv(
        RESULTS_DIR / "split_assignments.csv"
    )

    validate_assignment_ids(splits, assignments)

    raw, _, _ = load_dataset(dataset_path)
    cleaned, _ = preprocess_dataset(raw)
    reconstructed = split_dataset(cleaned)

    validate_splits(cleaned, splits)

    for name in EXPECTED_COUNTS:
        pd.testing.assert_frame_equal(
            splits[name],
            reconstructed[name]
        )

    model_hash = file_sha256(model_path)

    # Load only the trusted locally trained model.
    model = joblib.load(model_path)

    validate_model_configuration(model, report)

    validation_hash = verify_validation_predictions(
        model, splits["validation"]
    )

    for previous in (confidence_report, random_report):
        if previous["predictions_sha256"] != validation_hash:
            raise ValueError("Validation predictions changed.")

        if previous["dataset_split"] != "validation":
            raise ValueError("Unexpected validation split.")

        if previous["target_abstention_rate"] != 0.2:
            raise ValueError("Unexpected abstention rate.")

    if random_report["repetitions"] != 100:
        raise ValueError("Unexpected repetition count.")

    if random_report["master_seed"] != 42:
        raise ValueError("Unexpected random seed.")

    confidence_hash = file_sha256(
        RESULTS_DIR / "validation_confidence_metrics.json"
    )

    if random_report["confidence_report_sha256"] != confidence_hash:
        raise ValueError("Validation confidence report changed.")

    integrity = {
        "model_path": str(model_path),
        "model_sha256": model_hash,
        "dataset_sha256": file_sha256(dataset_path),
        "train_sha256": file_sha256(DATA_DIR / "train.csv"),
        "validation_sha256": file_sha256(DATA_DIR / "validation.csv"),
        "test_sha256": file_sha256(DATA_DIR / "test.csv"),
        "split_assignments_sha256": file_sha256(
            RESULTS_DIR / "split_assignments.csv"
        ),
        "model_report_sha256": file_sha256(
            RESULTS_DIR / "model_report.json"
        ),
        "split_report_sha256": file_sha256(
            RESULTS_DIR / "split_report.json"
        ),
        "validation_predictions_sha256": validation_hash,
        "validation_confidence_report_sha256": confidence_hash,
        "validation_random_report_sha256": file_sha256(
            RESULTS_DIR / "validation_random_metrics.json"
        ),
        "checks": {
            "raw_dataset_verified": True,
            "train_and_validation_hashes_verified": True,
            "split_assignments_verified": True,
            "split_reconstruction_verified": True,
            "no_sample_or_sentence_overlap": True,
            "model_configuration_verified": True,
            "validation_predictions_reproduced": True,
            "abstention_settings_verified": True
        }
    }

    return model, splits["test"], integrity