# 📚 Dataset — Financial PhraseBank

## 📌 Source

- **Dataset:** Financial PhraseBank
- **Version:** 1.0
- **Configuration:** Sentences_50Agree
- **Language:** English
- **Labels:** Positive, Negative, Neutral
- **Original samples:** 4,846
- **License:** CC BY-NC-SA 3.0
- **Download date:** 2027-01-01

## 📥 Download

The dataset is available at:

https://huggingface.co/datasets/takala/financial_phrasebank

Place the original dataset file in this directory:

`Sentences_50Agree.txt`

The original file must remain unchanged.

The raw and processed datasets are excluded from version control.

## 🔐 Data Integrity

- **Filename:** Sentences_50Agree.txt
- **Encoding:** ISO-8859-1
- **Raw records:** 4,846
- **Valid records:** 4,846
- **Invalid records:** 0

**Verified SHA-256:**

`bb1b4df6de05d50b146f87a9d4d024b69f947066445f2384f014c3564c1612c8`

The dataset hash was verified during final project validation.

## 🧹 Preprocessing

The preprocessing pipeline performs:

- Whitespace normalization
- Invalid record validation
- Removal of records with conflicting labels
- Removal of duplicate sentences
- Preservation of original sample identifiers

Financial terminology, numerical values, punctuation,
and negation expressions are preserved.

### Preprocessing Results

| Operation | Records |
|---|---:|
| Original records | 4,846 |
| Invalid records removed | 0 |
| Conflicting-label records removed | 4 |
| Duplicate records removed | 6 |
| Total removed records | 10 |
| Final cleaned records | 4,836 |

### Class Distribution

| Class | Original | Cleaned |
|---|---:|---:|
| Negative | 604 | 604 |
| Neutral | 2,879 | 2,871 |
| Positive | 1,363 | 1,361 |
| **Total** | **4,846** | **4,836** |

## 📊 Dataset Splitting

The cleaned dataset was divided using a two-stage
stratified splitting strategy with `random_state=42`.

| Split | Negative | Neutral | Positive | Total |
|---|---:|---:|---:|---:|
| Train (60%) | 362 | 1,722 | 817 | 2,901 |
| Validation (20%) | 121 | 574 | 272 | 967 |
| Test (20%) | 121 | 575 | 272 | 968 |
| **Total** | **604** | **2,871** | **1,361** | **4,836** |

The percentages represent the target split ratios.

No overlapping sample identifiers or identical
normalized sentences were found across the three splits.

## ⚙️ Data Preparation

Run the following commands from the repository root
after activating the Python environment:

```bash
python main.py --stage validate
python main.py --stage preprocess
```

The preprocessing stage generates:

```text
data/
├── README.md
├── Sentences_50Agree.txt
└── processed/
    ├── cleaned.csv
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

Dataset statistics, preprocessing reports, split
assignments, and integrity information are stored
in the `results/` directory.

## 📖 Citation

Malo, P., Sinha, A., Korhonen, P., Wallenius, J.,
& Takala, P. (2014).
Good debt or bad debt: Detecting semantic
orientations in economic texts.
*Journal of the Association for Information Science
and Technology, 65*(4), 782–796.

## ⚖️ License and Usage

Financial PhraseBank is distributed under the
Creative Commons Attribution-NonCommercial-ShareAlike
3.0 license (CC BY-NC-SA 3.0).

https://creativecommons.org/licenses/by-nc-sa/3.0/

The dataset is used for academic, non-commercial
research in this project.

Raw datasets, processed datasets, and derived files
containing original dataset sentences are maintained
locally by default.

Users must obtain the dataset from its documented
source and comply with the applicable license terms.

The dataset license does not automatically determine
the software license of this repository.