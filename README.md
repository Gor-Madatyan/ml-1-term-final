# Airline Passenger Satisfaction — ML Final Exam Project

Final exam project for the first-term Machine Learning course. The task is **binary classification**: predict whether an airline passenger is `satisfied` or `neutral or dissatisfied` from their profile, flight details, and 14 in-flight service ratings.

Dataset: [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (Kaggle) — ~104k train rows and ~26k test rows, 22 features. The test split has labels and serves as the final hold-out.

## Result

The final model is a **tuned random forest**. It scores **96.45% accuracy** on the test split (F1 0.959, ROC-AUC 0.995), which was used only once, after the model was chosen. Cross-validation on train gave almost the same accuracy, 96.43%. See [Final test](#final-test).

The project has four steps:

1. **EDA** (`notebooks/01_eda.ipynb`): data quality, the target, the features and which of them carry the most signal.
2. **Baselines** (`notebooks/02_baselines.ipynb`): simple models on minimal preprocessing, as a reference point.
3. **Tuned models** (`src/models/`): one Python file per model.
4. **Final test** (`src/final_test.py`): the best model, scored once on the test split.

## Feature groups and selection (from EDA)

The 22 raw features and two identifier columns split into five groups. The service ratings form three clusters of their own. Correlations below are Pearson on the train split. For these correlations, a rating of `0` is treated as missing (it means "not applicable", see the EDA §6). The models handle it differently: they keep the `0` and get an extra column that marks it (see [Baselines](#baselines)).

### 1. Identifiers: no signal

| Column | Decision | Why |
|---|---|---|
| `Unnamed: 0` | **drop** | Row counter from the CSV export. |
| `id` | **drop** | Unique row ID. Satisfaction rate is flat across ID deciles (corr ≈ 0.01). |

### 2. Passenger profile

| Column | Decision | Why |
|---|---|---|
| `Customer Type` | keep | Loyal 48% satisfied vs disloyal 24%. Matters mainly for business travel (71% vs 24%). |
| `Age` | keep | Non-monotonic: ~20% satisfied at ≤ 20, ~39% at 21–39, ~58% at 40–59, ~27% at 60+. Needs bins or splines in linear models. |
| `Gender` | **drop** | 42.7% vs 43.9% satisfied, near-zero mutual information. |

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
| `Arrival Delay in Minutes` | **drop** | Duplicates departure delay and is the only column with missing values (0.3%), so dropping it also removes the need for imputation. |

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
| `Online boarding`, `Inflight wifi service`, `Inflight entertainment`, `Seat comfort` | keep | Top four ratings by correlation and mutual information. |
| `Leg room service`, `On-board service`, `Cleanliness`, `Baggage handling`, `Inflight service`, `Checkin service`, `Ease of Online booking`, `Food and drink` | keep | Moderate signal. Correlated within their cluster but not redundant. |
| `Departure/Arrival time convenient` | keep (weak) | Corr −0.05 and near the bottom on mutual information, but dropping it gives no real gain in any model (see [Drop test](#drop-test)). |
| `Gate location` | keep (weak) | Corr 0.00 with the target, but dropping it gives no real gain in any model (see [Drop test](#drop-test)). |

**Cluster averages are optional.** A per-cluster mean (booking, comfort, crew) could replace the 12 clustered columns in a compact linear model. With a regularized linear model or trees it isn't needed.

### Summary

| | Columns |
|---|---|
| **Drop** | `Unnamed: 0`, `id`, `Arrival Delay in Minutes` (redundant with departure delay), `Gender` (almost no signal) |
| **Keep** | `Customer Type`, `Age`, `Type of Travel`, `Class`, `Flight Distance`, `Departure Delay in Minutes`, and all 14 ratings |

### Drop test

`Gate location` and `Departure/Arrival time convenient` were drop candidates because of their near-zero correlation with the target. **Dropping them is unnecessary, so both stay.** Change in mean accuracy when they are removed from the baselines (20,000-row sample, 5-fold CV repeated with 3 shuffles, 15 folds in total):

| Model | Accuracy with both | Drop `Gate location` | Drop `Departure/Arrival time convenient` | Drop both |
|---|---|---|---|---|
| Logistic regression (lasso) | 0.9025 | +0.0003 | −0.0006 | −0.0036 |
| k-nearest neighbors | 0.9286 | −0.0001 | −0.0010 | −0.0011 |
| Decision tree | 0.9343 | +0.0004 | +0.0003 | +0.0002 |
| Random forest (`min_samples_leaf=10`) | 0.9415 | −0.0005 | +0.0005 | −0.0003 |
| Random forest (default) | 0.9530 | −0.0005 | −0.0002 | −0.0007 |
| Logistic regression (polynomial) | 0.9429 | −0.0004 | +0.0003 | −0.0011 |

No drop gains even 0.001, and dropping both makes the lasso worse in all 15 folds. Dropping `Departure/Arrival time convenient` here also removes its "rating is `0`" column. This was a one-off check that is not saved in a notebook or in `reports/`.

## Baselines

Step-by-step notebook: [`notebooks/02_baselines.ipynb`](notebooks/02_baselines.ipynb).

The reference point for later improvements: simple models on the same minimally preprocessed data, with at most one setting changed from the library defaults so that none of them clearly overfits. The polynomial logistic regression is an experiment on top of that. Scores are means over 5-fold stratified CV on the train split (± is the standard deviation across folds). The test split was not used here.

Preprocessing (`src/preprocessing.py`):

- **Drop** `Unnamed: 0`, `id`, `Arrival Delay in Minutes`, `Gender`. The weak ratings `Gate location` and `Departure/Arrival time convenient` stay in (see [Drop test](#drop-test)).
- **No imputation.** Arrival delay was the only column with missing values. The `0` = "not applicable" ratings (7.9% of rows) stay as `0`.
- **"Rating is `0`" columns** for the six ratings with more than 100 zeros in train: wifi, time convenient, online booking, food and drink, online boarding, leg room. The other eight have at most 14 zeros.
- One-hot encode categoricals, standardize numerics and the "rating is `0`" columns.

The scores below come from a 20,000-row sample of the train split, which the notebook uses for speed. Set `N_ROWS = None` there to use all rows; the `alpha` values then have to be chosen again, because their effect depends on the number of rows.

Settings: for overfitting models, one parameter is raised to the weakest setting tried that brings the train–validation gap down to about 1 point (1.6 for the tree). Lasso does not overfit, so it gets the strongest penalty tried that costs practically no accuracy. The sweeps are in the notebook.

| Model | Setting | Accuracy | F1 (satisfied) | ROC-AUC | Train accuracy | Gap |
|---|---|---|---|---|---|---|
| Logistic regression (polynomial) | squares + interactions, `alpha=10` | 0.9428 ± 0.0028 | 0.9331 | 0.9880 | 0.9483 | 0.006 |
| Random forest | `min_samples_leaf=10` | 0.9410 ± 0.0050 | 0.9311 | 0.9876 | 0.9510 | 0.010 |
| Decision tree | `min_samples_leaf=20` | 0.9322 ± 0.0050 | 0.9206 | 0.9798 | 0.9482 | 0.016 |
| k-nearest neighbors | `n_neighbors=11` | 0.9293 ± 0.0071 | 0.9162 | 0.9764 | 0.9397 | 0.010 |
| Logistic regression (lasso) | `alpha=30` | 0.9031 ± 0.0048 | 0.8877 | 0.9643 | 0.9029 | 0.000 |
| Dummy (majority class) | – | 0.5666 ± 0.0001 | 0.0000 | 0.5000 | 0.5666 | 0.000 |

**Lasso sets 3 of 28 weights to 0** at practically no cost in accuracy: `Class_Eco`, `Age` and the "rating is `0`" column of `Food and drink`. A zero only means the linear model does not need the feature: `Age` matters, but its effect is not a straight line. The weak ratings `Gate location` and `Departure/Arrival time convenient` both keep a weight.

**Polynomial features help logistic regression.** Interactions between features lift the lasso from 0.903 to 0.940, and interactions plus squares to 0.943, with a gain in every fold. The gain does not come from the `0` ratings: on passengers without any, it is 4.4 points (0.898 → 0.943). The lead over the regularized forest is within the spread between folds, and the default forest (0.952) is still better.

**The wifi "rating is `0`" column is one of the strongest features** in the lasso: almost everyone with a wifi rating of `0` is satisfied, nothing like a low rating.

With library defaults the overfitting models scored:

| Model | Accuracy | Train accuracy | Problem |
|---|---|---|---|
| Random forest | 0.9518 | 1.0000 | Fully grown trees memorize the training rows |
| Decision tree | 0.9312 | 1.0000 | Same |
| k-nearest neighbors | 0.9268 | 0.9482 | Mild overfitting |

These were validation scores too, so they were not inflated by the memorization. The default forest really is 1.1 points better on unseen folds than the regularized one: **a tuned forest should beat 0.9518, not just 0.9410.**

Per-fold scores are in `reports/baseline_folds.csv`.

**What the baselines get wrong.** Passengers with a wifi rating of 4 are 19% of the sample but cause 52–73% of each model's errors. Every model also misses satisfied passengers more often than it wrongly predicts satisfaction.

## Tuned models

Each model was tuned on the 20,000-row sample and then cross-validated on all 103,904 training rows, with the same preprocessing, folds and metrics as the baselines. The decision tree's pruning strength was chosen again on all rows, because it depends on the number of rows.

### What was optimized

| Model | What held the baseline back | What changed |
|---|---|---|
| [Random forest](src/models/random_forest.py) | The leaf limit closed the train–validation gap but cost accuracy | No leaf limit, half of the features offered at each split (`max_features=0.5`), entropy instead of Gini, 200 trees |
| [Logistic regression](src/models/logistic_regression.py) | A linear model cannot bend, and ratings entered as plain numbers | One-hot ratings, splines for `Age` and `Flight Distance`, and each rating combined with customer type, travel type, class, wifi and online boarding, on top of the polynomial features (`alpha=10`) |
| [Decision tree](src/models/decision_tree.py) | The leaf limit also blocked useful small splits | Cost-complexity pruning instead (`ccp_alpha=0.0001`), entropy instead of Gini |
| [k-nearest neighbors](src/models/knn.py) | Every feature counted equally in the distance, even noise | Features weighted by random forest importance (learned inside each fold), Manhattan distance, closer neighbors count more (`n_neighbors=11`) |

### Scores

Accuracy is the mean over 5-fold CV (± is the standard deviation across folds). F1 and ROC-AUC are for all rows.

| Model | Baseline (20k rows) | Tuned (20k rows) | Tuned (all rows) | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random forest** | 0.9410 | 0.9565 | **0.9643 ± 0.0009** | 0.9580 | 0.9949 |
| Logistic regression | 0.9428 | 0.9572 | 0.9598 ± 0.0012 | 0.9529 | 0.9936 |
| Decision tree | 0.9322 | 0.9456 | 0.9595 ± 0.0009 | 0.9523 | 0.9921 |
| k-nearest neighbors | 0.9293 | 0.9416 | 0.9516 ± 0.0008 | 0.9433 | 0.9881 |

The logistic regression baseline is the polynomial one. The decision tree's 20,000-row score uses `ccp_alpha=0.0005`. The scores for all rows are saved in `reports/tuned_summary.csv` and, per fold, in `reports/tuned_folds.csv`, except for the logistic regression: its scores come from an earlier run with the same features and settings, which was not repeated because it takes over 30 minutes.

- **The random forest is the best model.** A train accuracy of 1.0 is normal for it: each tree memorizes its rows, and averaging cancels most of that. It is therefore judged by validation accuracy only.
- **More rows help the forest, tree and k-NN**, by 0.8, 1.4 and 1.0 points. The logistic regression gains only 0.3.
- **Logistic regression was limited by its features.** With the extended set it matches the pruned tree, but it uses well over 1,000 columns and is by far the slowest model to train.
- **The decision tree is the best simple alternative**: about 0.5 points behind the forest, and it trains in about a second.

Two one-off checks, not saved in the repository, put the forest in context. Gradient boosting (`HistGradientBoostingClassifier`) reached 0.9647, so about 0.965 looks like the practical ceiling with these features. The forest with default settings scored 0.9623 on all rows, so most of its strength comes from the data and only 0.2 points from tuning.

The settings were chosen on the same folds that are reported here, which makes the CV scores slightly optimistic. The test split gives the independent check.

## Final test

The forest was fitted on all training rows and scored on the 25,976 test rows (`src/final_test.py`, saved in `reports/final_test.csv`):

| | Accuracy | F1 (satisfied) | ROC-AUC |
|---|---|---|---|
| Cross-validation on train | 0.9643 | 0.9580 | 0.9949 |
| **Test split** | **0.9645** | **0.9589** | **0.9949** |

The two agree, so there is no sign that tuning overfitted the validation folds.

| | Predicted dissatisfied | Predicted satisfied |
|---|---|---|
| **Actually neutral or dissatisfied** | 14,302 | 271 |
| **Actually satisfied** | 651 | 10,752 |

- **The model is cautious about predicting satisfaction.** It misses 5.7% of satisfied passengers but wrongly calls only 1.9% of the others satisfied.
- **A wifi rating of 4 is still the hard case.** These passengers are 19% of the test split and cause 82% of the errors (757 of 922). Their error rate is 15.2%, against at most 1.3% for every other wifi rating.
- **The most important features** are `Online boarding`, `Inflight wifi service`, `Type of Travel` and business class, in line with the EDA.

## Possible improvements

- Design features for passengers with a wifi rating of 4, where almost all remaining errors are.
- Tune the decision threshold inside CV, since the model misses satisfied passengers more often than the reverse.
- Draw a shallow tree (depth 3–4) as a readable picture of the main rules.

## Project structure

```
.
├── data/
│   ├── raw/              # downloaded CSVs (train.csv, test.csv), git-ignored
│   └── processed/        # for cleaned / feature-engineered data (empty for now)
├── notebooks/
│   ├── 01_eda.ipynb      # exploratory data analysis
│   └── 02_baselines.ipynb  # baseline models on minimal preprocessing
├── reports/              # baseline, tuned and final test scores
├── src/
│   ├── download_data.py  # fetches the Kaggle dataset into data/raw/
│   ├── preprocessing.py  # column drops, encoding, scaling, "rating is 0" columns, row sampling
│   ├── evaluation.py     # shared CV folds and metrics
│   ├── models/           # tuned models; each file exports build_model()
│   │   ├── random_forest.py
│   │   ├── logistic_regression.py
│   │   ├── decision_tree.py
│   │   └── knn.py
│   └── final_test.py     # scores the final model on test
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

Use a tuned model in Python (from the project root):

```python
from src.models.random_forest import build_model
from src.preprocessing import load_split

X, y = load_split("train")
model = build_model().fit(X, y)
```

Reproduce the final test scores:

```bash
uv run python -m src.final_test  # final model on the test split
```

Open the notebooks with JupyterLab:

```bash
uv run jupyter lab notebooks/
```

Or open them in VS Code and select the `.venv` interpreter as the kernel. Both notebooks read from `data/raw/`, so run the download step first.

Re-run the baselines notebook from the command line (also rewrites `reports/`). The polynomial models take most of the time, and all rows (`N_ROWS = None`) take much longer than the default sample:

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
