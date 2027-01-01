# Research Protocol

## Research Question

Does abstaining on the lowest-confidence 20% of
financial sentiment predictions reduce the error rate
more than random abstention at the same coverage?

## Dataset

- Financial PhraseBank
- Sentences_50Agree
- Labels: positive, negative, neutral

## Preprocessing

- Normalize whitespace
- Remove invalid and empty records
- Remove exact duplicates
- Exclude and log conflicting duplicate labels
- Preserve meaningful financial information

## Data Split

- Training: 60%
- Validation: 20%
- Testing: 20%
- Two-stage stratified split
- Random state: 42

## Feature Extraction

- TF-IDF
- ngram_range: (1, 2)
- lowercase: True
- norm: l2
- use_idf: True
- smooth_idf: True
- sublinear_tf: False

## Classifier

- Logistic Regression
- C: 1.0
- max_iter: 2000
- solver: lbfgs
- L2 regularization
- class_weight: None

## Confidence Score

Maximum predicted class probability.

## Evaluation Policies

1. Full coverage
2. Confidence-based abstention
3. Random abstention

For N test samples, abstain on floor(0.2 * N)
samples under both abstention policies.

Break confidence ties using stable sample IDs.

Random abstention uses uniform sampling without
replacement, repeated 100 times.

## Evaluation Metrics

- Error rate and coverage
- Absolute and relative error reduction
- Fraction of errors referred
- Random baseline mean, standard deviation and percentiles
- One-sided hypergeometric test
- Risk-coverage curve (50% to 100%)
- Confusion matrix
- Macro-F1
- Per-class precision, recall, F1 and coverage
- Analysis of up to 20 high-confidence errors

## Research Integrity

- Fit TF-IDF and classifier on training data only
- No test-set tuning
- No test labels in abstention decisions
- No data leakage
- No fabricated results
- Report unfavorable results
- Record dataset provenance and library versions
- Save split IDs, seeds and predictions
- Document AI assistance

## Implementation and verification notes

The original research question, experimental design,
dataset version, data partitioning strategy, model
configuration and primary abstention budget remained
unchanged throughout the experiment.

The recorded scikit-learn environment used the
equivalent alpha = 1 parameterization for the
prespecified C = 1 regularization setting.

Both abstention policies were developed and verified
using validation predictions before final test evaluation.

The primary abstention budget remained 20 percent.
Additional risk-coverage operating points were analyzed
descriptively and were not used to select a new budget.

Qualitative error analysis was performed using
AI-assisted draft explanations followed by reported
researcher review. It is not presented as independent
human coding.

Final verification reproduced the abstention decisions,
statistical calculations and analysis artifacts using
frozen predictions, without retraining the model.

All 181 unit tests and 14 final validation checks passed.

The original experimental results were preserved.