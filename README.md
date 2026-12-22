# Airline Passenger Satisfaction — ML Final Exam Project

Final exam project for the first-term Machine Learning course. The task is **binary classification**: predict whether an airline passenger is `satisfied` or `neutral or dissatisfied` from their profile, flight details, and 14 in-flight service ratings.

Dataset: [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (Kaggle) — ~104k train rows and ~26k test rows, 22 features. The test split has labels and serves as the final hold-out.

## Current status

EDA is done and **baselines** are in place (see [Baselines](#baselines)). The first feature step, [encoding the N/A ratings](#shared-step-encode-the-na-ratings-done), is done and helps every model. The remaining feature engineering and tuning are planned in [Directions](#directions).

What exists:

- Environment setup with [uv](https://docs.astral.sh/uv/) (Python 3.12).
- A script that downloads the dataset from Kaggle into `data/raw/`.
- An EDA notebook covering data quality, the target, categorical and numeric features, missing values, the service ratings, train/test comparison, and a quick untuned baseline. It ends with a summary table of findings and what they mean for modeling.
- A baselines notebook that walks through minimal preprocessing and cross-validates simple, lightly regularized models on it.
- An N/A encoding notebook that compares ways to keep the "not applicable" ratings visible to each model.

## Feature groups and selection (from EDA)

The 22 raw features split into five groups. The service ratings form three clusters of their own. Correlations below are Pearson on the train split. For ratings, `0` is treated as missing (it means "not applicable", see the EDA §6).

### 1. Identifiers: no signal

| Column | Decision | Why |
|---|---|---|
| `Unnamed: 0` | **drop** | Row counter from the CSV export. |
| `id` | **drop** | Unique row ID. Satisfaction rate is flat across ID deciles (corr ≈ 0.01). |

### 2. Passenger profile

| Column | Decision | Why |
|---|---|---|
| `Customer Type` | keep | Loyal 48% satisfied vs disloyal 24%. The effect only exists for business travel. |
| `Age` | keep | Non-monotonic: ~20% satisfied at ≤ 20, ~58% at 40–59, ~27% at 60+. Needs bins or splines in linear models. |
| `Gender` | **drop candidate** | 42.7% vs 43.9% satisfied, near-zero mutual information. |

### 3. Trip

| Column | Decision | Why |
|---|---|---|
| `Type of Travel` | keep | One of the strongest features: business 58% vs personal 10% satisfied. |
| `Class` | keep | Business 69%, Eco Plus 25%, Eco 19%. Interacts strongly with `Type of Travel`. |
| `Flight Distance` | keep | Corr 0.30 with the target. Right-skewed; `log1p` it for linear models. Partly a proxy for class. |

### 4. Delays: near-duplicates

`Departure Delay in Minutes` and `Arrival Delay in Minutes` are **96.5% correlated** and the median gap between them is 1 minute. Both are weak (corr with target −0.05 / −0.06): satisfaction drops once a delay passes ~15 minutes and then stays flat.

| Column | Decision | Why |
|---|---|---|
| `Departure Delay in Minutes` | keep | Has no missing values. `log1p` or bin (0 / 1–15 / >15) for linear models. |
| `Arrival Delay in Minutes` | **drop** (or merge into one feature) | Duplicates departure delay and is the only column with missing values (0.3%). If kept, fill missing values from departure delay. |

### 5. Service ratings (14 columns, scale 1–5, `0` = not applicable)

No pair of ratings is a near-duplicate (max correlation 0.69), so there is no hard multicollinearity. The ratings do form three clear clusters with low correlation between them:

| Cluster | Columns | Within-cluster corr | Signal |
|---|---|---|---|
| **5a. Booking & convenience** (before the flight) | `Inflight wifi service`, `Ease of Online booking`, `Departure/Arrival time convenient`, `Gate location` | 0.36–0.69 | Mixed: wifi strong (0.39), booking moderate (0.24), the other two ≈ 0 |
| **5b. Cabin comfort** | `Seat comfort`, `Inflight entertainment`, `Cleanliness`, `Food and drink` | 0.58–0.69 | Moderate–strong (0.21–0.40) |
| **5c. Crew & handling** | `Inflight service`, `Baggage handling`, `On-board service`, `Leg room service` | 0.36–0.63 | Moderate (0.24–0.32) |
| Not clustered | `Online boarding` (bridges 5a and 5b: 0.47 with wifi, 0.44 with seat comfort), `Checkin service` (≤ 0.24 with everything) | – | Online boarding is the single strongest feature (0.57); check-in is moderate (0.24) |

The most similar pairs: `Cleanliness` ↔ `Inflight entertainment` (0.69), `Inflight wifi service` ↔ `Ease of Online booking` (0.69), `Cleanliness` ↔ `Seat comfort` (0.68), `Cleanliness` ↔ `Food and drink` (0.66), `Inflight service` ↔ `Baggage handling` (0.63).

| Column | Decision | Why |
|---|---|---|
| `Online boarding`, `Inflight wifi service`, `Inflight entertainment`, `Seat comfort` | keep | Top four ratings by correlation and mutual information. Wifi ∈ {0, 5} → 99.2% satisfied, so encode wifi as a category in linear models. |
| `Leg room service`, `On-board service`, `Cleanliness`, `Baggage handling`, `Inflight service`, `Checkin service`, `Ease of Online booking`, `Food and drink` | keep | Moderate signal. Correlated within their cluster but not redundant. |
| `Departure/Arrival time convenient` | keep for now (weak) | Corr −0.05 and near the bottom on mutual information. Second drop candidate in this group. |
| `Gate location` | **drop candidate** | Corr 0.00 with the target. It correlates ~0.5 with booking and time-convenient, so it adds noise to that cluster without adding signal. |

The ratings also need these encoding steps:

- **Encode `0` separately** in every rating: set it to `NaN` and add a `*_is_na` flag (or one-hot the score). Leaving `0` on the scale costs logistic regression ~3 accuracy points.
- **Add `n_na_ratings`** (the number of `0` answers per row): 3 N/A answers → 85% satisfied, 4 → 99%.
- **Cluster averages are optional.** A per-cluster mean (booking, comfort, crew) could replace the 12 clustered columns in a compact linear model. With L2 regularization or tree models it isn't needed.

### Summary

| | Columns |
|---|---|
| **Drop** | `Unnamed: 0`, `id`, `Arrival Delay in Minutes` (redundant with departure delay) |
| **Drop candidates** (confirm with feature importance / ablation) | `Gender`, `Gate location`, then `Departure/Arrival time convenient` |
| **Keep** | `Customer Type`, `Age`, `Type of Travel`, `Class`, `Flight Distance`, `Departure Delay in Minutes`, and the remaining 12 ratings |
| **Add** | `*_is_na` flags for ratings, `n_na_ratings` |

For tree models, dropping the weak columns should change little: trees mostly ignore uninformative features. The decision matters mainly for the logistic regression baseline. Drop candidates stay in until feature importance or an ablation in CV confirms they don't help.

## Baselines

Step-by-step notebook: [`notebooks/02_baselines.ipynb`](notebooks/02_baselines.ipynb).

The reference point for later improvements: simple models on the same minimally preprocessed data, with at most one setting changed from the library defaults so that none of them clearly overfits or underfits. Scores are means over 5-fold stratified CV on the train split (± is the standard deviation across folds). The test split has not been used.

Preprocessing (`src/preprocessing.py`):

- **Drop** `Unnamed: 0`, `id`, `Arrival Delay in Minutes`. The drop candidates (`Gender`, `Gate location`, ...) stay in.
- **Fill missing with the most frequent value**, fitted inside each fold. With arrival delay gone, the only missing values are the `0` = "not applicable" ratings (7.9% of rows).
- One-hot encode categoricals, standardize numerics. For logistic regression only, the ratings are one-hot encoded too.

Settings: for overfitting models, one parameter is raised to the weakest setting tried that brings the train–validation gap down to about 1 point. The sweeps are in the notebook.

| Model | Setting | Accuracy | F1 (satisfied) | ROC-AUC | Train accuracy | Gap |
|---|---|---|---|---|---|---|
| Random forest | `min_samples_leaf=10` | 0.9465 ± 0.0005 | 0.9369 | 0.9896 | 0.9565 | 0.010 |
| Decision tree | `min_samples_leaf=20` | 0.9451 ± 0.0019 | 0.9357 | 0.9851 | 0.9556 | 0.011 |
| k-nearest neighbors | `n_neighbors=11` | 0.9251 ± 0.0020 | 0.9107 | 0.9737 | 0.9349 | 0.010 |
| Logistic regression | one-hot ratings | 0.9188 ± 0.0022 | 0.9047 | 0.9698 | 0.9188 | 0.000 |
| Dummy (majority class) | – | 0.5667 ± 0.0000 | 0.0000 | 0.5000 | 0.5667 | 0.000 |

With library defaults the scores were:

| Model | Accuracy | Train accuracy | Problem |
|---|---|---|---|
| Random forest | 0.9559 | 1.0000 | Fully grown trees memorize the training rows |
| Decision tree | 0.9385 | 1.0000 | Same |
| k-nearest neighbors | 0.9222 | 0.9445 | Mild overfitting |
| Logistic regression | 0.8860 | 0.8862 | Underfits: ratings forced onto a linear scale |

These were validation scores too, so they were not inflated by the memorization. The default forest really is 0.9 points better on unseen folds than the regularized one: **a tuned forest should beat 0.9559, not just 0.9465.**

**Known weakness:** filling the `0` ratings discards signal. Leaving them as plain `0` instead changes accuracy as follows: random forest 0.9465 → 0.9545, logistic regression 0.9188 → 0.9337 (there `0` becomes its own one-hot column). This is fixed in the [shared step](#shared-step-encode-the-na-ratings-done) below.

To compare a new model fairly, score it with `evaluate()` from `src/evaluation.py`, which uses the same folds. Per-fold scores are in `reports/baseline_folds.csv`.

## Directions

Each direction starts from one baseline model, fixes what holds that model back, and ends with one tuned pipeline. Comparing the finalists on the same folds gives the final setup. The shared step is done; the rest is a plan, not tested yet unless a score is given.

| # | Baseline model | Start (CV accuracy, after the N/A step) | What holds it back | Main lever |
|---|---|---|---|---|
| [A](#a-logistic-regression-build-the-non-linearity-by-hand) | Logistic regression | 0.9337 | Cannot express curves or interactions | Feature engineering |
| [B](#b-k-nearest-neighbors-fix-the-distance) | k-nearest neighbors | 0.9380 | Every feature counts equally in the distance, even noise | Feature selection and weighting |
| [C](#c-decision-tree-control-the-growth) | Decision tree | 0.9511 | One tree is unstable; only leaf size is limited so far | Pruning |
| [D](#d-random-forest-tune-and-regularize) | Random forest | 0.9545 (default: 0.9621) | Weak features dilute the random splits; leaf limit costs accuracy | `max_features`, leaf size |

**Suggested order:** D → A → C → B. D is the likeliest winner. A and C are worth finishing even if they lose, because they are the interpretable models for the report.

### Shared step: encode the N/A ratings (done)

Notebook: [`notebooks/03_na_encoding.ipynb`](notebooks/03_na_encoding.ipynb). Six encodings were compared for each model on the baseline folds. The table shows the simplest one that no other beats by the [keep rule](#choosing-the-final-setup).

| Model | Best encoding | `make_preprocessor` options | Baseline | Accuracy | ROC-AUC | Gap |
|---|---|---|---|---|---|---|
| Random forest | zero kept | `keep_zeros=True` | 0.9465 | 0.9545 ± 0.0008 | 0.9922 | 0.009 |
| Random forest (default settings) | zero kept | `keep_zeros=True` | 0.9559 | **0.9621 ± 0.0005** | 0.9936 | 0.038 |
| Decision tree | zero kept | `keep_zeros=True` | 0.9451 | 0.9511 ± 0.0012 | 0.9879 | 0.009 |
| k-nearest neighbors | fill + 5 flags + count | `na_flags=NA_RATINGS, na_count=True` | 0.9251 | 0.9380 ± 0.0012 | 0.9812 | 0.009 |
| Logistic regression | zero kept, one-hot | `onehot_ratings=True, keep_zeros=True` | 0.9188 | 0.9337 ± 0.0005 | 0.9789 | 0.000 |

All gains hold on 5 of 5 folds. Flags for the nine rarely skipped ratings do not help. Per-fold scores for every encoding are in `reports/na_encoding_folds.csv`.

### A. Logistic regression: build the non-linearity by hand

- **Why:** train and validation accuracy are equal (0.934), so it needs better features, not more regularization. One-hot ratings (+3.3 points) and the N/A level (+1.5) are already in.
- **Data:** start from one-hot ratings with zeros kept, then add one group at a time, in this order:
  1. `Class × Type of Travel` and `Customer Type × Type of Travel` interactions.
  2. Splines or bins for `Age`; `log1p` for `Flight Distance`; delay as 0 / 1–15 / >15 minutes.
  3. Interactions between `Type of Travel` and the top ratings (online boarding, wifi).
- **Model:** tune `C` on a log scale (0.01–100) with L2. Then try L1 to see which features survive, which also tests the drop candidates.
- **Done when:** a new feature group no longer improves the score. Keep the result as the interpretable reference.

### B. k-nearest neighbors: fix the distance

- **Why:** after standardization, `Gender` and `Gate location` weigh as much as `Online boarding`.
- **Data:** start from fill + 5 flags + count; `log1p` distance and delay; remove `Gender`, `Gate location` and `Departure/Arrival time convenient` one by one. Then multiply the scaled features by their mutual information, computed inside the fold. As an alternative, replace the correlated clusters with cluster means or PCA.
- **Model:** tune `n_neighbors` (5–50), `weights` (uniform, distance) and `p` (1, 2).
- **Done when:** it is clear whether weighting closes the gap to the forest. If not, stop: prediction is also slow on this much data.

### C. Decision tree: control the growth

- **Why:** the default tree had a 6-point gap between train (1.00) and validation (0.9385) accuracy. `min_samples_leaf=20` already cuts it to 1 point (0.9451); joint tuning may do better.
- **Data:** zero kept (0.9511). No scaling, `log1p` or bins needed.
- **Model:** tune `min_samples_leaf` (5–100) and `max_depth` (6–20), or prune with `ccp_alpha`. Compare `gini` and `entropy`.
- **Done when:** the gap is small without losing validation accuracy. Also save a shallow tree (depth 3–4) as a readable picture of the main rules.

### D. Random forest: tune and regularize

- **Why:** it is the best model in the baseline table, and stays so after the N/A step: 0.9545 regularized, 0.9621 with default settings. The tuned forest has to beat 0.9621.
- **Data:** zero kept. Use permutation importance on validation folds to test the drop candidates.
- **Model:** set `n_estimators` to 300–500, then tune `max_features` (`sqrt`, 0.3, 0.5), `min_samples_leaf` (1–10) and `max_depth`. Try `ExtraTreesClassifier` with the same settings.
- **Done when:** more trees or a wider search no longer help. A train accuracy near 1.0 is normal for a forest, so judge it by validation score only.

### Choosing the final setup

1. **Same folds:** score every experiment with `evaluate()`, and keep all fitted steps (fills, scaling, feature selection, weights) inside the pipeline.
2. **One change at a time:** settle the data first, then tune the model on the winning data.
3. **Keep a change only if it is real:** mean accuracy rises by at least 0.001 and at least 4 of the 5 folds improve. Use ROC-AUC, then F1, to break ties; if still tied, take the simpler setup.
4. **Log every run** in `reports/`, including the ones that did not help.
5. **Retest the winning data steps** on the other finalists when they apply. The best setup may combine one direction's features with another direction's model.
6. **Test split once:** choose the winner on CV, refit it on all of train, then score it on test a single time. Many experiments on the same folds make CV scores slightly optimistic, so expect test to be a little lower.

Results (tuned CV scores, fill in as directions finish):

| Direction | Best data setup | Best parameters | Accuracy | F1 | ROC-AUC | Verdict |
|---|---|---|---|---|---|---|
| A. Logistic regression | | | | | | |
| B. k-nearest neighbors | | | | | | |
| C. Decision tree | | | | | | |
| D. Random forest | | | | | | |

## Project structure

```
.
├── data/
│   ├── raw/              # downloaded CSVs (train.csv, test.csv), git-ignored
│   └── processed/        # for cleaned / feature-engineered data (empty for now)
├── notebooks/
│   ├── 01_eda.ipynb      # exploratory data analysis
│   ├── 02_baselines.ipynb  # baseline models on minimal preprocessing
│   └── 03_na_encoding.ipynb  # ways to encode the "not applicable" ratings
├── reports/              # scores per experiment (per fold and summary)
├── src/
│   ├── download_data.py  # fetches the Kaggle dataset into data/raw/
│   ├── evaluation.py     # shared CV folds and metrics
│   └── preprocessing.py  # column drops, imputation, encoding, scaling
├── pyproject.toml        # dependencies and the `download-data` command
└── uv.lock
```

## Setup

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python 3.12 itself if needed.

```bash
# 1. Install dependencies (creates .venv/)
uv sync

# 2. Download the dataset into data/raw/
uv run download-data
```

The download uses `kagglehub`. Public datasets usually download without login. If it asks for credentials, create a Kaggle API token (Kaggle → Settings → API) and either place `kaggle.json` in `~/.kaggle/` or set `KAGGLE_USERNAME` and `KAGGLE_KEY`.

## Usage

Open the EDA notebook with JupyterLab:

```bash
uv run jupyter lab notebooks/01_eda.ipynb
```

Or open it in VS Code and select the `.venv` interpreter as the kernel. The notebook reads data from `../data/raw/`, so run the download step first.

Re-run the baselines notebook from the command line (about 5 minutes; also rewrites `reports/`):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_baselines.ipynb
```

The N/A encoding notebook runs the same way, with `notebooks/03_na_encoding.ipynb` (also about 5 minutes).

Lint and format with ruff:

```bash
uv run ruff check .
uv run ruff format .
```

## Dependencies

- **Core:** pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, seaborn, kagglehub
- **Dev:** jupyterlab, ipykernel, ruff
