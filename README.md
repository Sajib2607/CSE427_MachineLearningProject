# CSE427 Machine Learning Project

Machine learning pipelines for **network intrusion detection** and **cyber attack classification**. The project compares classical supervised learners on three security-related datasets: a synthetic cyber-attack log corpus, the [UNSW-NB15](https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/) benchmark, and the [NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) refinement of KDD Cup 99.

Implementation lives in Jupyter notebooks (Google Colab / Kaggle oriented). A written report is included as `cse427_FinalReport.pdf`.

---

## Table of contents

- [Project overview](#project-overview)
- [Repository structure](#repository-structure)
- [Datasets](#datasets)
- [Notebooks](#notebooks)
- [Models and methodology](#models-and-methodology)
- [Results summary](#results-summary)
- [Getting started](#getting-started)
- [Dependencies](#dependencies)
- [Known limitations](#known-limitations)
- [References](#references)

---

## Project overview

| Goal | Approach |
|------|----------|
| Detect whether traffic is **normal or malicious** | Binary classification (`Normal` vs `Attack`) |
| Identify **attack type or category** | Multiclass classification (3–10+ classes depending on dataset) |
| Compare model families fairly | Shared preprocessing (`ColumnTransformer` / encoding) and the same three scikit-learn classifiers |

All notebooks follow the same high-level workflow:

1. Load and clean data (deduplication, drop ID columns, handle missing values).
2. Define **binary** and/or **multiclass** targets.
3. Build a preprocessing pipeline (imputation, scaling, one-hot or label encoding).
4. Train **Logistic Regression**, **Random Forest**, and **Histogram Gradient Boosting**.
5. Report **accuracy**, **macro F1**, and **classification reports**; some notebooks add confusion matrices and ROC curves.

---

## Repository structure

```
CSE427_MachineLearningProject/
├── README.md                 # This file
├── cse427_FinalReport.pdf    # Course final report (methodology & analysis)
├── dataset1.ipynb            # Dataset 1: cybersecurity attack logs (multiclass)
├── Dataset2.ipynb            # Dataset 2: UNSW-NB15 (binary + multiclass)
└── Dataset3.ipynb            # Dataset 3: NSL-KDD (binary + multiclass)
```

There is **no bundled CSV data** in the repository. You must download each dataset separately (see [Datasets](#datasets)).

---

## Datasets

### Dataset 1 — Cybersecurity attack logs (`dataset1.ipynb`)

| Property | Value |
|----------|--------|
| File | `cybersecurity_attacks.csv` (not included in repo) |
| Rows | ~40,000 |
| Columns | 25 (network flow metadata, logs, user/device info) |
| Target | `Attack Type` — **3 classes**: DDoS, Intrusion, Malware |
| Split | 80% train / 20% test (`random_state=42`, stratified) |

**Features (examples):** timestamp, source/destination IP and ports, protocol, packet length, traffic type, payload text, malware indicators, severity, geo-location, firewall/IDS fields, and more.

**Obtain the data:** Place `cybersecurity_attacks.csv` on Google Drive (or locally) and update the path in the first code cell. The notebook currently uses:

```text
/content/drive/MyDrive/Cse427/Project /cybersecurity_attacks.csv
```

---

### Dataset 2 — UNSW-NB15 (`Dataset2.ipynb`)

| Property | Value |
|----------|--------|
| Source | [Kaggle: dhoogla/unswnb15](https://www.kaggle.com/datasets/dhoogla/unswnb15) |
| Loader | `kagglehub.dataset_download('dhoogla/unswnb15')` |
| Binary target | `label` — `0` = Normal, `1` = Attack |
| Multiclass target | `attack_cat` (when present in the downloaded files) |
| Test set size | ~49,971 records (from saved notebook outputs) |

The notebook auto-discovers `.csv`, `.txt`, `.arff`, or `.parquet` files under the download directory and uses official train/test splits when filenames allow; otherwise it performs a stratified 80/20 split.

---

### Dataset 3 — NSL-KDD (`Dataset3.ipynb`)

| Property | Value |
|----------|--------|
| Source | [Kaggle: hassan06/nslkdd](https://www.kaggle.com/datasets/hassan06/nslkdd) |
| Loader | `kagglehub.dataset_download('hassan06/nslkdd')` |
| Train file | `KDDTrain+.txt` |
| Test file | `KDDTest+.txt` |
| Binary target | `normal` → Normal, all other labels → Attack |
| Multiclass target | Mapped to **DoS**, **Probe**, **R2L**, **U2R**, or **Normal** from fine-grained attack names |
| Test set size | ~22,544 records (from saved notebook outputs) |

Fine-grained labels (e.g. `neptune`, `portsweep`, `buffer_overflow`) are grouped into the standard KDD attack families before multiclass training.

---

## Notebooks

### `dataset1.ipynb` — Attack type prediction (multiclass only)

**Pipeline highlights:**

- Label-encodes all object columns (including high-cardinality text fields).
- Median imputation + `StandardScaler` on numeric columns (`Source Port`, `Destination Port`, `Packet Length`, `Anomaly Scores`).
- Most-frequent imputation on categoricals.

**Models:** Logistic Regression (`solver='saga'`), Random Forest (`n_estimators=200`), HistGradientBoosting (`max_iter=200`).

**Evaluation:** Accuracy, classification report, multiclass confusion matrices, one-vs-rest ROC curves (matplotlib + seaborn).

**Note:** Reported test accuracy is ~**33%** for all three models. With many categorical/text features and only three balanced-looking classes, this dataset is difficult for tabular models without stronger feature engineering or text-specific handling.

---

### `Dataset2.ipynb` — UNSW-NB15 intrusion detection

**Pipeline highlights:**

- Robust file discovery after `kagglehub` download.
- `ColumnTransformer`: median impute + scale numerics; most-frequent impute + dense `OneHotEncoder` for categoricals.
- `class_weight='balanced'` (and `balanced_subsample` for Random Forest) to handle class imbalance.

**Tasks:**

| Task | Labels |
|------|--------|
| Binary | Normal vs Attack |
| Multiclass | `attack_cat` categories (if column exists) |

**Extra cells:** Confusion matrix plots and ROC curves for binary models (`pos_label='Attack'`).

---

### `Dataset3.ipynb` — NSL-KDD intrusion detection

**Pipeline highlights:**

- Explicit KDD column names for `KDDTrain+.txt` / `KDDTest+.txt`.
- Drops `label`, `difficulty`, and derived target columns from features.
- Same `ColumnTransformer` pattern as Dataset 2.
- Helper functions map raw attack names to **DoS / Probe / R2L / U2R / Normal**.

**Tasks:** Binary (Normal vs Attack) and multiclass (attack family).

**Extra cells:** Subplot grids for binary confusion matrices and ROC curves; multiclass confusion matrices.

---

## Models and methodology

| Model | Role | Typical settings in this project |
|-------|------|----------------------------------|
| **Logistic Regression** | Linear baseline, fast | `max_iter` 1000–10000; `class_weight='balanced'` on imbalanced sets (UNSW-NB15) |
| **Random Forest** | Nonlinear ensemble, feature interactions | `n_estimators` 200–800; `n_jobs=-1`; balanced subsample where used |
| **HistGradientBoosting** | Strong tabular gradient boosting | `max_iter` 200–600; tuned `learning_rate` on NSL-KDD |

**Metrics:**

- **Accuracy** — overall correct predictions.
- **Macro F1** — unweighted mean F1 across classes; better indicator when classes are imbalanced (especially multiclass).
- **Classification report** — per-class precision, recall, and F1.

Preprocessing is fit **only on training data** inside sklearn `Pipeline` objects where used, which avoids leakage from scaling or encoding on the test set.

---

## Results summary

Approximate metrics from executed notebook outputs (your runs may vary slightly with library versions or data snapshots).

### Dataset 1 — Multiclass attack type (8,000 test samples)

| Model | Test accuracy |
|-------|----------------|
| Logistic Regression | ~0.33 |
| Random Forest | ~0.32 |
| HistGradient Boosting | ~0.33 |

All three models perform near chance for this encoding-heavy dataset; see [Known limitations](#known-limitations).

---

### Dataset 2 — UNSW-NB15 (~49,971 test samples)

**Binary (Normal vs Attack)**

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Logistic Regression (balanced) | 0.73 | 0.73 |
| Random Forest (balanced) | 0.82 | 0.82 |
| HistGradient Boosting | **0.83** | **0.82** |

**Multiclass (`attack_cat`)**

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Logistic Regression (balanced) | 0.52 | 0.33 |
| Random Forest (balanced) | 0.76 | 0.50 |
| HistGradient Boosting | 0.77 | 0.46 |

Binary detection is strong; fine-grained category separation remains harder (typical for UNSW-NB15 multiclass setups).

---

### Dataset 3 — NSL-KDD (22,544 test samples)

**Binary**

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Logistic Regression | 0.75 | 0.75 |
| Random Forest | 0.77 | 0.77 |
| HistGradient Boosting | **0.80** | **0.80** |

**Multiclass (DoS / Probe / R2L / U2R / Normal)**

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Logistic Regression | 0.76 | 0.57 |
| Random Forest | 0.75 | 0.50 |
| HistGradient Boosting | 0.77 | 0.54 |

HistGradient Boosting gives the best binary trade-off on this split; multiclass macro F1 reflects rarity of R2L and U2R attacks.

---

## Getting started

### Option A — Google Colab (recommended for `dataset1.ipynb`)

1. Upload or open the notebook in [Google Colab](https://colab.research.google.com/).
2. Mount Google Drive and place `cybersecurity_attacks.csv` at the path referenced in the notebook (or edit the path).
3. Run all cells top to bottom.

### Option B — Kaggle / kagglehub (recommended for `Dataset2.ipynb` and `Dataset3.ipynb`)

1. Install [Kaggle API credentials](https://www.kaggle.com/docs/api) if you use the CLI; for `kagglehub`, follow [kagglehub documentation](https://github.com/Kaggle/kagglehub).
2. Run the first cell in each notebook to download data via `kagglehub`.
3. **Update hardcoded paths** if needed:
   - Dataset 2 uses the dynamic path returned by `kagglehub`.
   - Dataset 3 also references `/kaggle/input/nslkdd/...` — on a local machine, point `TRAIN_PATH` and `TEST_PATH` to the extracted `.txt` files from the download folder.

### Option C — Local Jupyter

```bash
git clone https://github.com/Sajib2607/CSE427_MachineLearningProject.git
cd CSE427_MachineLearningProject
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt   # if you create one; see Dependencies below
jupyter notebook
```

Install dependencies manually if you do not add a `requirements.txt`:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn kagglehub jupyter
```

---

## Dependencies

| Package | Used for |
|---------|----------|
| `pandas` | Loading CSV/TXT, feature tables |
| `numpy` | Numerical operations |
| `scikit-learn` | Preprocessing, models, metrics |
| `matplotlib` | Confusion matrices, ROC plots |
| `seaborn` | Styling in `dataset1.ipynb` |
| `kagglehub` | Downloading UNSW-NB15 and NSL-KDD in Colab/Kaggle |
| `jupyter` / Colab | Notebook runtime |

Python **3.9+** is recommended for current scikit-learn releases.

---

## Known limitations

1. **Dataset 1 paths** — Hardcoded Google Drive path; must be changed for local or team environments.
2. **Dataset 1 performance** — Label-encoding raw text fields (payload, user agent, geo strings) creates very high cardinality and weak signal; ~33% accuracy is expected without TF-IDF, embeddings, or feature selection.
3. **Dataset 3 paths** — Mix of `kagglehub` download and `/kaggle/input/...` paths; local runs require path edits.
4. **Class imbalance** — Rare attack types (especially R2L/U2R in KDD-derived sets) hurt multiclass macro F1 even when accuracy looks acceptable.
5. **Reproducibility** — Notebooks were developed in Colab/Kaggle; library versions and exact Kaggle dataset revisions can shift metrics slightly.
6. **No production API** — Training and evaluation only; no deployed model serving or real-time detection pipeline.

**Possible extensions:** SMOTE or other resampling, PCA/feature selection, XGBoost/LightGBM, deep learning on flow sequences, or SMOTE + cost-sensitive learning for rare classes.

---

## References

- Moustafa, N., & Slay, J. (2015). **UNSW-NB15**: a comprehensive data set for network intrusion detection systems. [UNSW-NB15 dataset page](https://www.unsw.adfa.edu.au/unsw-canberra-cyber/cybersecurity/ADFA-NB15-Datasets/)
- Tavallaee, M., Bagheri, E., Lu, W., & Ghorbani, A. A. (2009). **NSL-KDD** Data Set. [UNB CIS NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html)
- Scikit-learn documentation: [User Guide — Supervised learning](https://scikit-learn.org/stable/supervised_learning.html)

---

## Report

For full problem statement, literature context, and detailed analysis, see **`cse427_FinalReport.pdf`** in the repository root.

---

## License and academic use

This repository was created for **CSE427** coursework. If you reuse the notebooks or report, cite the original datasets and course requirements appropriately. Dataset licenses follow Kaggle and the respective dataset publishers (UNSW, UNB/CIC).
