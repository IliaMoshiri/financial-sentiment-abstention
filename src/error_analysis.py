import numpy as np
import pandas as pd


MAX_ERROR_SAMPLES = 20


ERROR_CATEGORIES = {
    "semantic_ambiguity": (
        "Ambiguous sentiment or multiple plausible interpretations."
    ),
    "financial_terminology": (
        "Financial terminology requiring domain knowledge."
    ),
    "mixed_sentiment": (
        "Positive and negative signals within the same sentence."
    ),
    "context_dependency": (
        "Sentiment depends on missing external context."
    ),
    "negation_or_comparison": (
        "Negation, contrast or comparative expressions."
    ),
    "lexical_representation": (
        "Possible limitation of lexical TF-IDF representation."
    ),
    "possible_label_ambiguity": (
        "The reference label may have an alternative interpretation."
    ),
    "other": "Other plausible explanation.",
    "uncertain": "Insufficient evidence to assign a category."
}


def extract_high_confidence_errors(
    decisions,
    test_data,
    limit=MAX_ERROR_SAMPLES
):
    """Extract deterministically ranked incorrect predictions."""

    if not isinstance(limit, int) or not 0 <= limit <= 20:
        raise ValueError("Limit must be between 0 and 20.")

    if not decisions["sample_id"].is_unique:
        raise ValueError("Duplicate decision IDs.")

    if not test_data["sample_id"].is_unique:
        raise ValueError("Duplicate test IDs.")

    if set(decisions["sample_id"]) != set(test_data["sample_id"]):
        raise ValueError("Test sample IDs do not match.")

    merged = decisions.merge(
        test_data[["sample_id", "sentence", "label"]],
        on="sample_id",
        how="inner",
        validate="one_to_one"
    )

    if not merged["true_label"].eq(merged["label"]).all():
        raise ValueError("Test labels do not match.")

    errors = merged.loc[
        merged["true_label"] != merged["predicted_label"]
    ].copy()

    errors = errors.sort_values(
        ["confidence", "sample_id"],
        ascending=[False, True]
    ).head(limit).reset_index(drop=True)

    errors.insert(0, "rank", range(1, len(errors) + 1))

    errors["decision"] = np.where(
        errors["abstained"],
        "abstained",
        "retained"
    )

    columns = [
        "rank",
        "sample_id",
        "sentence",
        "true_label",
        "predicted_label",
        "prob_negative",
        "prob_neutral",
        "prob_positive",
        "confidence",
        "decision"
    ]

    return errors[columns]


def create_review_template(errors):
    """Create an independent qualitative review worksheet."""

    review = errors.copy()

    review["primary_category"] = ""
    review["secondary_category"] = ""
    review["evidence_from_text"] = ""
    review["researcher_explanation"] = ""
    review["review_certainty"] = ""
    review["review_status"] = "pending"

    return review


def summarize_error_analysis(predictions, errors):
    """Summarize observed errors without assigning causes."""

    incorrect = predictions.loc[
        predictions["true_label"]
        != predictions["predicted_label"]
    ]

    correct = predictions.loc[
        predictions["true_label"]
        == predictions["predicted_label"]
    ]

    def confidence_summary(data):
        values = data["confidence"]

        if values.empty:
            return {"count": 0, "mean": None, "median": None}

        return {
            "count": len(values),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "minimum": float(values.min()),
            "maximum": float(values.max())
        }

    transitions = (
        errors.groupby(
            ["true_label", "predicted_label"]
        ).size().reset_index(name="count")
    )

    return {
        "total_predictions": len(predictions),
        "total_errors": len(incorrect),
        "selected_high_confidence_errors": len(errors),
        "selected_retained_errors": int(
            errors["decision"].eq("retained").sum()
        ),
        "selected_abstained_errors": int(
            errors["decision"].eq("abstained").sum()
        ),
        "correct_confidence_statistics": confidence_summary(
            correct
        ),
        "incorrect_confidence_statistics": confidence_summary(
            incorrect
        ),
        "selected_error_transitions": transitions.to_dict(
            orient="records"
        ),
        "proposed_error_categories": ERROR_CATEGORIES,
        "category_source": "AI-assisted proposed framework",
        "human_review_status": "pending",
        "verified_qualitative_findings": [],
        "interpretation": (
            "Error categories are candidate explanations, "
            "not established causal findings."
        )
    }