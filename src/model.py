import inspect

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42


def build_pipeline():
    """Build the baseline classification pipeline."""

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=False
    )

    classifier_params = {
        "max_iter": 2000,
        "solver": "lbfgs",
        "class_weight": None,
        "random_state": RANDOM_STATE
    }

    parameters = inspect.signature(
        LogisticRegression
    ).parameters

    # Regularization strength compatibility
    if "alpha" in parameters:
        classifier_params["alpha"] = 1.0
    else:
        classifier_params["C"] = 1.0

    # L2 penalty compatibility
    penalty = parameters.get("penalty")

    if penalty is None or penalty.default == "deprecated":
        classifier_params["l1_ratio"] = 0.0
    else:
        classifier_params["penalty"] = "l2"

    classifier = LogisticRegression(
        **classifier_params
    )

    return Pipeline([
        ("tfidf", vectorizer),
        ("classifier", classifier)
    ])


def train_model(train_data):
    """Fit the pipeline using training data only."""

    pipeline = build_pipeline()

    pipeline.fit(
        train_data["sentence"],
        train_data["label"]
    )

    return pipeline


def generate_predictions(pipeline, data):
    """Generate labels, probabilities and confidence scores."""

    probabilities = pipeline.predict_proba(
        data["sentence"]
    )

    classes = pipeline.named_steps[
        "classifier"
    ].classes_

    predicted_labels = classes[
        np.argmax(probabilities, axis=1)
    ]

    confidence_scores = np.max(
        probabilities,
        axis=1
    )

    predictions = pd.DataFrame({
        "sample_id": data["sample_id"].to_numpy(),
        "true_label": data["label"].to_numpy(),
        "predicted_label": predicted_labels
    })

    for index, label in enumerate(classes):
        predictions[f"prob_{label}"] = (
            probabilities[:, index]
        )

    predictions["confidence"] = confidence_scores

    predictions["is_correct"] = (
        predictions["true_label"]
        == predictions["predicted_label"]
    )

    return predictions