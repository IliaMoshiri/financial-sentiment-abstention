import numpy as np
import pandas as pd


def generate_test_predictions(model, test_data):
    """Generate predictions without fitting the model."""

    data = test_data.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    if not data["sample_id"].is_unique:
        raise ValueError("Duplicate test sample IDs.")

    probabilities = model.predict_proba(
        data["sentence"]
    )

    predicted_labels = model.predict(
        data["sentence"]
    )

    classes = np.asarray(model.classes_)

    if set(classes) != {
        "negative", "neutral", "positive"
    }:
        raise ValueError("Unexpected prediction classes.")

    if probabilities.shape != (len(data), 3):
        raise ValueError("Invalid probability dimensions.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities.")

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError("Invalid probability values.")

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        rtol=0,
        atol=1e-10
    )

    expected_labels = classes[
        probabilities.argmax(axis=1)
    ]

    np.testing.assert_array_equal(
        predicted_labels,
        expected_labels
    )

    predictions = pd.DataFrame({
        "sample_id": data["sample_id"],
        "true_label": data["label"],
        "predicted_label": predicted_labels
    })

    for label in ("negative", "neutral", "positive"):
        index = np.where(classes == label)[0][0]

        predictions[f"prob_{label}"] = (
            probabilities[:, index]
        )

    predictions["confidence"] = probabilities.max(axis=1)

    predictions["is_correct"] = (
        predictions["true_label"]
        == predictions["predicted_label"]
    )

    return predictions