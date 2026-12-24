# Airline Passenger Satisfaction

Final project for the first-term Machine Learning course. The task is binary classification: predict whether an airline passenger is `satisfied` or `neutral or dissatisfied`.

Dataset: [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (Kaggle), with 103,904 train rows, 25,976 test rows and 22 features.

**Result:** the best model is a tuned random forest, with **96.45% accuracy** on the test split.

## Key observations from the EDA

- **The classes are fairly balanced:** 57% neutral or dissatisfied, 43% satisfied.
- **Travel type and class matter most among the trip features.** 58% of business travelers are satisfied, but only 10% of personal ones. By class: Business 69%, Eco Plus 25%, Eco 19%.
- **`Online boarding` is the strongest single feature** (correlation 0.57 with the target), followed by the entertainment, seat comfort and wifi ratings.
- **The effect of age is not a straight line.** Satisfaction peaks at 40–59 (58%) and is much lower for passengers aged 20 or under (20%) and 60 or over (27%).
- **A rating of `0` means "not applicable", not a bad score.** Almost everyone with a wifi rating of `0` is satisfied, so the models get extra columns that mark these zeros.
- **Four columns were dropped:** the two identifiers, `Gender` (almost no signal) and `Arrival Delay in Minutes` (96.5% correlated with departure delay, and the only column with missing values).

## Models and scores

All scores in this table are mean accuracy over 5-fold cross-validation on the train split. Baselines used a 20,000-row sample; tuned models are shown on the same sample and on all rows.

| Model | Baseline (20k rows) | Tuned (20k rows) | Tuned (all rows) |
|---|---|---|---|
| **Random forest** | 0.9410 | 0.9565 | **0.9643** |
| Logistic regression | 0.9427 | 0.9572 | 0.9598 |
| Decision tree | 0.9322 | 0.9456 | 0.9595 |
| k-nearest neighbors | 0.9293 | 0.9416 | 0.9516 |

For reference, always predicting the majority class scores 0.5666, and a plain logistic regression without polynomial features scores 0.9031.

| Model | Baseline | Tuned version |
|---|---|---|
| [Random forest](src/models/random_forest.py) | `min_samples_leaf=10` | No leaf limit, 200 trees, entropy, `max_features=0.5` |
| [Logistic regression](src/models/logistic_regression.py) | Lasso on polynomial features, `alpha=10` | Added one-hot ratings, splines for age and distance, and rating combinations |
| [Decision tree](src/models/decision_tree.py) | `min_samples_leaf=20` | Pruning (`ccp_alpha=0.0001` on all rows, `0.0005` on 20k) instead of a leaf limit, entropy |
| [k-nearest neighbors](src/models/knn.py) | `n_neighbors=11` | Features weighted by importance, Manhattan distance, closer neighbors count more |

### Final test

The random forest was chosen by cross-validation, fitted on all train rows and scored on the test split:

| Accuracy | F1 (satisfied) | ROC-AUC |
|---|---|---|
| **0.9645** | 0.9589 | 0.9949 |

## Web app

A Svelte and TypeScript frontend with a FastAPI backend serving the final random forest. Each of the 200 seats in the plane is one tree: edit the passenger and the seats show how every tree votes.

```bash
docker compose up --build
```

Then open <http://localhost:8080> (API docs at `/api/docs`). The first start downloads the dataset if `data/raw/` is empty and fits the model, which is then reused until the model code or data changes. Use `WEB_PORT=3000 docker compose up` for another port.

To develop without Docker (after the setup below), run the API and the frontend in two terminals:

```bash
uv run --group api python -m backend.train
uv run --group api uvicorn backend.main:app --reload
```

```bash
cd frontend && npm install && npm run dev
```

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync               # install dependencies
uv run download-data  # download the dataset into data/raw/
```

If the download asks for credentials, create a Kaggle API token and save it as `~/.kaggle/kaggle.json`.

## Usage

Fit the final model and score it on the test split:

```bash
uv run python -m src.final_test
```

Open the EDA and baseline notebooks:

```bash
uv run jupyter lab notebooks/
```

Use a tuned model in Python, from the project root:

```python
from src.models.random_forest import build_model
from src.preprocessing import load_split

X, y = load_split("train")
model = build_model().fit(X, y)
```
