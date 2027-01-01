from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


LABELS = ["negative", "neutral", "positive"]


def evaluate_predictions(predictions):
    """Calculate classification performance metrics."""

    if predictions.empty:
        raise ValueError("No predictions to evaluate.")

    y_true = predictions["true_label"]
    y_pred = predictions["predicted_label"]

    accuracy = float(
        accuracy_score(y_true, y_pred)
    )

    correct = int((y_true == y_pred).sum())
    incorrect = len(predictions) - correct

    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS
    )

    return {
        "total_samples": len(predictions),
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "accuracy": accuracy,
        "error_rate": incorrect / len(predictions),
        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0
            )
        ),
        "per_class_metrics": {
            label: report[label]
            for label in LABELS
        },
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": matrix.tolist()
        }
    }