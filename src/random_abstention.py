import numpy as np

from src.abstention import (
    ABSTENTION_RATE,
    get_abstention_count
)


MASTER_SEED = 42
N_REPETITIONS = 100


def create_run_seeds(
    master_seed=MASTER_SEED,
    repetitions=N_REPETITIONS
):
    """Create independent reproducible random streams."""

    if repetitions <= 0:
        raise ValueError("Repetitions must be positive.")

    root = np.random.SeedSequence(master_seed)

    return root.spawn(repetitions)


def select_random_samples(
    sample_ids,
    seed,
    rate=ABSTENTION_RATE
):
    """Select sample IDs uniformly without replacement."""

    if sample_ids.isna().any():
        raise ValueError("Missing sample IDs.")

    if not sample_ids.is_unique:
        raise ValueError("Duplicate sample IDs.")

    ids = np.sort(sample_ids.to_numpy())

    count = get_abstention_count(
        len(ids),
        rate
    )

    rng = np.random.Generator(
        np.random.PCG64(seed)
    )

    selected = rng.choice(
        ids,
        size=count,
        replace=False
    )

    return np.sort(selected).tolist()


def apply_random_abstention(
    predictions,
    seed,
    rate=ABSTENTION_RATE
):
    """Mark randomly selected predictions as abstained."""

    abstained_ids = select_random_samples(
        predictions["sample_id"],
        seed,
        rate
    )

    decisions = predictions.copy()

    decisions["abstained"] = decisions[
        "sample_id"
    ].isin(abstained_ids)

    decisions["retained"] = ~decisions["abstained"]

    return decisions.sort_values(
        "sample_id"
    ).reset_index(drop=True)