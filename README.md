# 📊 Financial Sentiment Classification with Confidence-Based Abstention

![Python](https://img.shields.io/badge/Python-3.14-blue) ![Unit tests](https://img.shields.io/badge/Unit%20tests-181%20passed-brightgreen) ![Validation](https://img.shields.io/badge/Validation-14%2F14%20passed-brightgreen)

A controlled, reproducible study of selective classification on financial text using TF-IDF and Logistic Regression.

## 🎯 Research question

Does referring the lowest-confidence 20% of financial sentiment predictions reduce the error rate among retained predictions more than referring the same number of randomly selected samples?

The study evaluates an existing classification and abstention approach rather than proposing a new learning algorithm. Referral is simulated; no human classification performance is measured.

## 📚 Dataset

- **Dataset:** Financial PhraseBank, `Sentences_50Agree.txt` (at least 50% annotator agreement).
- **Classes:** Negative, Neutral, Positive.
- **Source:** [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank).
- **Dataset license:** [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Dataset-derived text remains subject to its applicable terms; the dataset license is not a software license for this repository.

Whitespace is normalized, invalid records are excluded, conflicting-label texts are removed entirely, and exact duplicates are removed while retaining the first sample ID. Numbers and financial expressions are preserved.

| Partition | Negative | Neutral | Positive | Total |
|---|---:|---:|---:|---:|
| Raw | 604 | 2,879 | 1,363 | 4,846 |
| Cleaned | 604 | 2,871 | 1,361 | 4,836 |
| Train | 362 | 1,722 | 817 | 2,901 |
| Validation | 121 | 574 | 272 | 967 |
| Test | 121 | 575 | 272 | 968 |

Two stratified splits produce approximately 60/20/20 partitions using random state 42. The vectorizer and classifier are fitted only on training data. Validation is used for pipeline checks; the test set is reserved for final evaluation.

## ⚙️ Methodology

| Component | Configuration |
|---|---|
| TF-IDF | Word unigrams and bigrams; lowercase; L2 normalization; IDF and smooth IDF enabled; sublinear TF disabled |
| Logistic Regression | L2 regularization; C = 1 (equivalent alpha = 1 in the recorded API); lbfgs; max_iter = 2000; no class weighting |
| Confidence | Maximum predicted class probability |
| Abstention budget | floor(0.20 × N) |
| Tie-breaking | Ascending sample ID |
| Random baseline | 100 repetitions, without replacement within each run; SeedSequence(42), PCG64 |

Three policies are compared on the same frozen test predictions:

1. **Full coverage:** retain every prediction.
2. **Confidence-based abstention:** refer the lowest-confidence predictions.
3. **Random abstention:** refer the same number of samples uniformly at random.

The primary outcome is the error rate among retained predictions. Coverage is the fraction of samples retained. The primary effect is the mean random selective error minus the confidence-based selective error, expressed in percentage points (pp).

## 📈 Test results

| Policy | Coverage | Retained | Error rate | Accuracy |
|---|---:|---:|---:|---:|
| Full coverage | 100% | 968 | 26.34% | 73.66% |
| Random abstention (mean) | 80.06% | 775 | 26.36% | 73.64% |
| Confidence-based abstention | 80.06% | 775 | **19.48%** | **80.52%** |

- Primary effect versus random abstention: **6.8735 pp** (26.08% relative reduction).
- Error reduction versus full coverage: 6.8591 pp.
- Random selective error: SD 0.7129 pp; empirical 2.5th–97.5th percentiles 25.03%–27.61% (not a confidence interval).
- Confidence-based referral captures 104 of 255 errors (40.78%) while referring 193 samples.
- Macro-F1: 0.6096 at full coverage; 0.6457 on the retained subset.
- All 100 recorded random runs have higher selective error than confidence-based abstention.

The one-sided exact hypergeometric test gives **p = 2.3972 × 10⁻²⁰**, conditional on 968 fixed predictions, 255 total errors, 775 retained samples and 151 retained errors. This measures the lower-tail probability under uniform random retention, not generalization to other datasets or models.

### Error comparison and risk–coverage

![Error rate comparison](figures/error_rate_comparison.png)

![Risk–coverage curve](figures/risk_coverage_curve.png)

The additional coverage points are descriptive; the prespecified 20% referral budget remains the primary operating point.

### Class-level coverage

![Class coverage](figures/class_coverage.png)

| Class | Confidence coverage | Random mean coverage |
|---|---:|---:|
| Negative | 52.89% | 80.36% |
| Neutral | 90.61% | 79.92% |
| Positive | 69.85% | 80.23% |

The confidence policy has a 37.72 pp class coverage gap. All 20 highest-confidence errors remain in the retained subset (15 Positive → Neutral and 5 Negative → Neutral). Higher retained accuracy therefore does not imply uniformly better class coverage or elimination of confident errors.

Additional figures: [random error distribution](figures/random_error_distribution.png), [confusion matrices](figures/confusion_matrices.png), and [confidence distribution](figures/confidence_distribution.png). PDF versions are stored alongside the PNG files.

## 🗂️ Project structure

```text
financial-sentiment-abstention/
├── main.py          # Command-line entry point
├── src/             # Data, model, abstention, evaluation and validation modules
├── tests/           # Unit tests
├── data/            # Dataset instructions and local data
├── models/          # Local fitted pipeline
├── results/         # Metrics, decisions, integrity reports and local reviews
├── figures/         # Scientific PNG and PDF figures
├── docs/            # Research protocol and AI interaction documentation
├── requirements.txt
└── README.md
```

| Main modules | Responsibility |
|---|---|
| `dataset.py`, `validation.py`, `preprocessing.py`, `splitting.py` | Load, audit, clean and split data |
| `model.py`, `experiment.py`, `evaluation.py` | Fit baseline and compute classification metrics |
| `abstention.py`, `selective_evaluation.py` | Confidence-based decisions and selective metrics |
| `random_abstention.py`, `random_evaluation.py` | Seeded random selection and summaries |
| `test_integrity.py`, `test_predictions.py`, `final_experiment.py`, `statistical_analysis.py` | Held-out evaluation and statistical analysis |
| `risk_coverage.py`, `error_analysis.py`, `visualization.py`, `analysis_experiment.py` | Scientific figures and error analysis |
| `analysis_integrity.py`, `final_validation.py` | Integrity and reproducibility checks |

## 🚀 Setup (Windows PowerShell)

Run from the repository root. Repository access is required if it is private.

```powershell
git clone git@github.com:IliaMoshiri/financial-sentiment-abstention.git
cd financial-sentiment-abstention
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Recorded environment: Python 3.14.0, scikit-learn 1.10.0, NumPy 2.6.0, pandas 3.1.2, SciPy 1.18.1 and joblib 1.6.0. Use the recorded `requirements.txt` for the complete dependency set.

Obtain the original dataset from the source above, review its terms, and place the unmodified `Sentences_50Agree.txt` in `data/`. See [dataset documentation](data/README.md). Expected SHA-256:

```text
bb1b4df6de05d50b146f87a9d4d024b69f947066445f2384f014c3564c1612c8
```

```powershell
Get-FileHash data/Sentences_50Agree.txt -Algorithm SHA256
```

## 🔁 Reproducibility

For a **fresh reproduction**, use a separate working copy with no previous frozen integrity report. The following commands create or overwrite local experimental artifacts; do not run them over the original archived experiment.

```powershell
python main.py --stage validate
python main.py --stage preprocess
python main.py --stage train
python main.py --stage confidence
python main.py --stage random
python main.py --stage test
python main.py --stage analysis
```

The confidence and random stages before `test` operate on validation predictions. The test stage evaluates the frozen model; analysis consumes the saved test predictions. The analysis stage creates blank review templates if absent. Qualitative reviews require separate human review of AI-assisted drafts; they cannot be recreated by running the numerical pipeline alone.

For the **original completed experiment**, retain its local dataset, model, results, figures and reviewed CSV files, and run only:

```powershell
python -m unittest discover -s tests -v
python main.py --stage verify
```

Recorded final verification: **181/181 unit tests passed; 14/14 validation checks passed; zero failures and warnings.** The report is saved to `results/final_validation_report.json`.

Verification checks the frozen inputs, exact split overlap, saved predictions, random selections, metrics, independent statistical calculation, PNG rendering, PDF signatures and review-file consistency. It does not retrain the model or establish visual equivalence of PDF files. A fresh run may have different binary hashes or rendering across environments; do not overwrite the archived report to bypass an integrity mismatch.

## ⚠️ Limitations and AI disclosure

- One dataset, one fixed split and one classical classifier; external generalization is not established.
- Class imbalance and unequal class coverage limit interpretation of aggregate improvements.
- Maximum predicted probability is a confidence score, not proof of calibrated uncertainty.
- Referral is simulated; human accuracy, cost and workload are not evaluated.
- The hypergeometric result is conditional on the fixed test predictions.
- Final verification does not prove complete retraining reproducibility, semantic deduplication or historical model identity at initial training.
- AI assisted research planning, implementation, documentation and qualitative error-analysis drafts. The researchers reported reviewing the drafts; these are not independent human coding or established causal explanations.

See [research protocol](docs/research_protocol.md) and [AI interaction documentation](docs/AI-Prompts.md).

## 📄 Research Documents

- [Scientific Research Paper](docs/Research-Paper.pdf)
- [AI Limitations Report](docs/AI-Limitation-Report.pdf)
- [Research Protocol](docs/research_protocol.md)
- [AI Prompt Documentation](docs/AI-Prompts.md)

## 👥 Researchers

**Ilia Moshiri · Behdad Mehrnia**  
Computer Engineering, Shahid Beheshti University  
Academic research project — supervised by Dr. Mosharraf.

## 📖 Dataset reference

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology, 65*(4), 782–796. https://doi.org/10.1002/asi.23062
