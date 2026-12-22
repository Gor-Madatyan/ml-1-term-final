# Airline Passenger Satisfaction — ML Final Exam Project

Final exam project for the first-term Machine Learning course. The task is **binary classification**: predict whether an airline passenger is `satisfied` or `neutral or dissatisfied` from their profile, flight details, and 14 in-flight service ratings.

Dataset: [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (Kaggle) — ~104k train rows and ~26k test rows, 22 features. The test split has labels and serves as the final hold-out.

## Current status

EDA is done and **default baselines** are in place (see [Baselines](#baselines)). Feature engineering and tuning have not started yet.

What exists:

- Environment setup with [uv](https://docs.astral.sh/uv/) (Python 3.12).
- A script that downloads the dataset from Kaggle into `data/raw/`.
- An EDA notebook covering data quality, the target, categorical and numeric features, missing values, the service ratings, train/test comparison, and a quick untuned baseline. It ends with a summary table of findings and what they mean for modeling.
- A baselines notebook that walks through minimal preprocessing and cross-validates the default models on it.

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

For gradient boosting, dropping the weak columns changes little: trees ignore uninformative features. The decision matters mainly for the logistic regression baseline. Drop candidates stay in until feature importance or an ablation in CV confirms they don't help.

## Baselines

Step-by-step notebook: [`notebooks/02_baselines.ipynb`](notebooks/02_baselines.ipynb).

The reference point for later improvements: library-default models, all trained on the same minimally preprocessed data. Scores are means over 5-fold stratified CV on the train split (± is the standard deviation across folds). The test split has not been used.

Preprocessing (`src/preprocessing.py`):

- **Drop** `Unnamed: 0`, `id`, `Arrival Delay in Minutes`. The drop candidates (`Gender`, `Gate location`, ...) stay in.
- **Fill missing with the most frequent value**, fitted inside each fold. With arrival delay gone, the only missing values are the `0` = "not applicable" ratings (7.9% of rows).
- One-hot encode categoricals, standardize numerics.

| Model | Accuracy | F1 (satisfied) | ROC-AUC | Train accuracy |
|---|---|---|---|---|
| Random forest | 0.9559 ± 0.0008 | 0.9480 | 0.9917 | 1.0000 |
| Decision tree | 0.9385 ± 0.0020 | 0.9292 | 0.9377 | 1.0000 |
| k-nearest neighbors | 0.9222 ± 0.0019 | 0.9076 | 0.9657 | 0.9445 |
| Logistic regression | 0.8860 ± 0.0033 | 0.8676 | 0.9518 | 0.8862 |
| Dummy (majority class) | 0.5667 ± 0.0000 | 0.0000 | 0.5000 | 0.5667 |

**Known weakness:** filling the `0` ratings discards signal. Leaving them as plain `0` instead changes accuracy as follows: random forest 0.9559 → 0.9621, but logistic regression 0.8860 → 0.8748. The N/A flags proposed above are the natural first improvement to test.

To compare a new model fairly, score it with `evaluate()` from `src/evaluation.py`, which uses the same folds. Per-fold scores are in `reports/baseline_folds.csv`.

## Project structure

```
.
├── data/
│   ├── raw/              # downloaded CSVs (train.csv, test.csv), git-ignored
│   └── processed/        # for cleaned / feature-engineered data (empty for now)
├── notebooks/
│   ├── 01_eda.ipynb      # exploratory data analysis
│   └── 02_baselines.ipynb  # default models on minimal preprocessing
├── reports/              # baseline scores (per fold and mean)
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

Re-run the baselines notebook from the command line (about a minute; also rewrites `reports/`):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_baselines.ipynb
```

Lint and format with ruff:

```bash
uv run ruff check .
uv run ruff format .
```

## Dependencies

- **Core:** pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, seaborn, kagglehub
- **Dev:** jupyterlab, ipykernel, ruff
