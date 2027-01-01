from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


COLORS = {
    "full": "#64748B",
    "random": "#D97706",
    "confidence": "#2563EB",
    "correct": "#2563EB",
    "incorrect": "#D97706"
}

LABELS = ["Negative", "Neutral", "Positive"]


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42
    })


def save_figure(fig, output_dir, name):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(
        output_dir / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        output_dir / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_error_comparison(data, output_dir):
    full = data["full"]
    confidence = data["confidence"]
    random = data["random"]

    stats = random["selective_error_rate_statistics"]

    values = [
        full["error_rate"],
        stats["mean"],
        confidence["selective_error_rate"]
    ]

    coverage = confidence["actual_coverage"]

    names = [
        "Full Coverage\n(100%)",
        f"Random Abstention\n({coverage:.2%})",
        f"Confidence-based\n({coverage:.2%})"
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    bars = ax.bar(
        names,
        values,
        color=[
            COLORS["full"],
            COLORS["random"],
            COLORS["confidence"]
        ],
        width=0.6
    )

    ax.errorbar(
        1,
        stats["mean"],
        yerr=stats["std"],
        fmt="none",
        color="black",
        capsize=5
    )

    for index, (bar, value) in enumerate(zip(bars, values)):
        offset = stats["std"] if index == 1 else 0

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset + 0.008,
            f"{value:.2%}",
            ha="center"
        )

    ax.set_ylabel("Error Rate")
    ax.set_title("Test Error Rate Comparison")
    ax.set_ylim(0, min(1, max(values) + stats["std"] + 0.06))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.2)

    fig.text(
        0.5, 0.01,
        "Random error bar: mean ± one standard deviation.",
        ha="center",
        fontsize=8
    )

    fig.subplots_adjust(bottom=0.18)

    save_figure(fig, output_dir, "error_rate_comparison")


def plot_risk_coverage(risk, output_dir):
    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(
        risk["actual_coverage"],
        risk["confidence_error_rate"],
        marker="o",
        linewidth=2,
        color=COLORS["confidence"],
        label="Confidence-based abstention"
    )

    ax.plot(
        risk["actual_coverage"],
        risk["random_expected_error_rate"],
        linestyle="--",
        linewidth=1.8,
        color=COLORS["random"],
        label="Random expectation"
    )

    primary = risk.loc[
        risk["is_primary_operating_point"]
    ].iloc[0]

    ax.scatter(
        primary["actual_coverage"],
        primary["confidence_error_rate"],
        color=COLORS["confidence"],
        s=85,
        zorder=5
    )

    ax.axvline(
        primary["actual_coverage"],
        linestyle=":",
        color=COLORS["full"],
        alpha=0.7
    )

    ax.annotate(
        "Primary operating point",
        (
            primary["actual_coverage"],
            primary["confidence_error_rate"]
        ),
        xytext=(0, -25),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

    ax.set_xlabel("Actual Coverage")
    ax.set_ylabel("Selective Error Rate")
    ax.set_title("Risk-Coverage Curve")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)

    save_figure(fig, output_dir, "risk_coverage_curve")


def plot_random_distribution(data, output_dir):
    values = data["random_runs"]["selective_error_rate"]

    stats = data["random"]["selective_error_rate_statistics"]

    confidence_error = data["confidence"]["selective_error_rate"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    ax.hist(
        values,
        bins=12,
        color=COLORS["full"],
        alpha=0.75,
        edgecolor="white",
        label="Random repetitions (n=100)"
    )

    ax.axvspan(
        stats["percentile_2_5"],
        stats["percentile_97_5"],
        color=COLORS["random"],
        alpha=0.12,
        label="Empirical 2.5th–97.5th percentiles"
    )

    ax.axvline(
        stats["mean"],
        color=COLORS["random"],
        linestyle="--",
        linewidth=2,
        label=f"Random mean: {stats['mean']:.2%}"
    )

    ax.axvline(
        confidence_error,
        color=COLORS["confidence"],
        linewidth=2,
        label=f"Confidence: {confidence_error:.2%}"
    )

    ax.set_xlabel("Selective Error Rate")
    ax.set_ylabel("Number of Repetitions")
    ax.set_title("Random Abstention Error Distribution")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, output_dir, "random_error_distribution")


def plot_class_coverage(data, output_dir):
    classes = ["negative", "neutral", "positive"]

    confidence = [
        data["confidence"]["class_coverage"][label]["coverage"]
        for label in classes
    ]

    random = [
        data["random"]["class_coverage_statistics"][label]["mean"]
        for label in classes
    ]

    x = np.arange(len(classes))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7, 4.5))

    first = ax.bar(
        x - width / 2,
        random,
        width,
        color=COLORS["random"],
        label="Random mean"
    )

    second = ax.bar(
        x + width / 2,
        confidence,
        width,
        color=COLORS["confidence"],
        label="Confidence-based"
    )

    for bars in (first, second):
        ax.bar_label(
            bars,
            labels=[f"{bar.get_height():.1%}" for bar in bars],
            padding=3,
            fontsize=9
        )

    ax.axhline(
        data["confidence"]["actual_coverage"],
        linestyle=":",
        color=COLORS["full"],
        label="Overall coverage"
    )

    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Class Coverage")
    ax.set_title("Coverage by True Sentiment Class")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, output_dir, "class_coverage")


def plot_confusion_matrices(data, output_dir):
    full = np.asarray(
        data["full"]["confusion_matrix"]["matrix"]
    )

    retained = np.asarray(
        data["confidence"][
            "retained_classification_metrics"
        ]["confusion_matrix"]["matrix"]
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(9, 4.3)
    )

    for ax, matrix, title in zip(
        axes,
        [full, retained],
        ["Full Coverage", "Confidence-based Abstention"]
    ):
        row_totals = matrix.sum(axis=1, keepdims=True)

        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0
        )

        ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=1
        )

        for i in range(3):
            for j in range(3):
                ax.text(
                    j, i,
                    f"{matrix[i, j]}\n({normalized[i, j]:.1%})",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if normalized[i, j] > 0.5 else "black"
                )

        ax.set_xticks(range(3), LABELS, rotation=25)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"{title}\nN = {matrix.sum()}")

    save_figure(fig, output_dir, "confusion_matrices")


def plot_confidence_distribution(data, output_dir):
    predictions = data["predictions"]

    correct = predictions.loc[
        predictions["is_correct"], "confidence"
    ]

    incorrect = predictions.loc[
        ~predictions["is_correct"], "confidence"
    ]

    bins = np.linspace(1 / 3, 1, 21)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    for values, color, label in [
        (correct, COLORS["correct"], "Correct"),
        (incorrect, COLORS["incorrect"], "Incorrect")
    ]:
        if len(values):
            ax.hist(
                values,
                bins=bins,
                weights=np.ones(len(values)) / len(values),
                alpha=0.5,
                color=color,
                edgecolor="white",
                label=f"{label} (n={len(values)})"
            )

    ax.set_xlabel("Maximum Predicted Class Probability")
    ax.set_ylabel("Proportion Within Group")
    ax.set_title("Confidence of Correct and Incorrect Predictions")
    ax.set_xlim(1 / 3, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, output_dir, "confidence_distribution")


def generate_all_figures(data, risk, output_dir="figures"):
    configure_style()

    plot_error_comparison(data, output_dir)
    plot_risk_coverage(risk, output_dir)
    plot_random_distribution(data, output_dir)
    plot_class_coverage(data, output_dir)
    plot_confusion_matrices(data, output_dir)
    plot_confidence_distribution(data, output_dir)