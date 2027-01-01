import hashlib
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from src.model import train_model, generate_predictions
from src.evaluation import evaluate_predictions
from src.validation import save_report


def file_sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def serialize_parameters(parameters):
    """Convert estimator parameters to JSON-safe values."""

    def convert(value):
        if isinstance(value, type):
            return f"{value.__module__}.{value.__name__}"

        if isinstance(value, np.generic):
            return convert(value.item())

        if isinstance(value, float) and not np.isfinite(value):
            return str(value)

        if isinstance(value, (tuple, list)):
            return [convert(item) for item in value]

        if isinstance(value, dict):
            return {
                key: convert(item)
                for key, item in value.items()
            }

        return value

    return convert(parameters)


def generate_model_report(pipeline, train_data,
                          validation_data):

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]

    return {
        "model": "TF-IDF + Logistic Regression",
        "training_samples": len(train_data),
        "validation_samples": len(validation_data),
        "number_of_features": len(vectorizer.vocabulary_),
        "classes": classifier.classes_.tolist(),
        "regularization": "L2",
        "tfidf_parameters": serialize_parameters(
            vectorizer.get_params()
        ),
        "classifier_parameters": serialize_parameters(
            classifier.get_params()
        ),
        "effective_C": 1.0,
        "effective_alpha": 1.0,
        "training_iterations": classifier.n_iter_.tolist(),
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__
        }
    }


def run_training():
    """Train on Train and evaluate on Validation only."""

    train_path = Path("data/processed/train.csv")
    validation_path = Path("data/processed/validation.csv")

    if not train_path.exists() or not validation_path.exists():
        raise FileNotFoundError(
            "Run the preprocessing stage first."
        )

    train_data = pd.read_csv(
        train_path,
        keep_default_na=False
    )

    validation_data = pd.read_csv(
        validation_path,
        keep_default_na=False
    )

    # Verify that training and validation data do not overlap
    if not set(train_data["sample_id"]).isdisjoint(
        validation_data["sample_id"]
    ):
        raise ValueError("Overlapping sample IDs detected.")

    if not set(train_data["sentence"]).isdisjoint(
        validation_data["sentence"]
    ):
        raise ValueError("Overlapping sentences detected.")

    pipeline = train_model(train_data)

    predictions = generate_predictions(
        pipeline,
        validation_data
    )

    metrics = evaluate_predictions(predictions)

    model_report = generate_model_report(
        pipeline,
        train_data,
        validation_data
    )

    model_report["train_sha256"] = file_sha256(
        train_path
    )

    model_report["validation_sha256"] = file_sha256(
        validation_path
    )

    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        pipeline,
        model_dir / "baseline_pipeline.joblib"
    )

    predictions.to_csv(
        results_dir / "validation_predictions.csv",
        index=False
    )

    save_report(
        metrics,
        results_dir / "validation_metrics.json"
    )

    save_report(
        model_report,
        results_dir / "model_report.json"
    )

    print("\nBaseline Model Training Completed")
    print("-" * 40)

    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(validation_data)}")
    print(
        f"Number of features: "
        f"{model_report['number_of_features']}"
    )

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Error rate: {metrics['error_rate']:.4f}")
    print(f"Macro precision: {metrics['macro_precision']:.4f}")
    print(f"Macro recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(metrics["confusion_matrix"]["matrix"]))

    print("\nModel saved to models/")
    print("Validation results saved to results/")