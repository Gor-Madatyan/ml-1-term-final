# Airline Passenger Satisfaction — ML Final Exam Project

Final exam project for the first-term Machine Learning course. The task is **binary classification**: predict whether an airline passenger is `satisfied` or `neutral or dissatisfied` from their profile, flight details, and 14 in-flight service ratings.

Dataset: [Airline Passenger Satisfaction](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) (Kaggle) — ~104k train rows and ~26k test rows, 22 features. The test split has labels and serves as the final hold-out.

## Current status

The project is at the **exploratory data analysis** stage. Modeling has not started yet.

What exists:

- Environment setup with [uv](https://docs.astral.sh/uv/) (Python 3.12).
- A script that downloads the dataset from Kaggle into `data/raw/`.
- An EDA notebook covering data quality, the target, categorical and numeric features, missing values, the service ratings, train/test comparison, and a quick untuned baseline. It ends with a summary table of findings and what they mean for modeling.

## Project structure

```
.
├── data/
│   ├── raw/              # downloaded CSVs (train.csv, test.csv), git-ignored
│   └── processed/        # for cleaned / feature-engineered data (empty for now)
├── notebooks/
│   └── 01_eda.ipynb      # exploratory data analysis
├── src/
│   └── download_data.py  # fetches the Kaggle dataset into data/raw/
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

Lint and format with ruff:

```bash
uv run ruff check .
uv run ruff format .
```

## Dependencies

- **Core:** pandas, numpy, scipy, scikit-learn, statsmodels, matplotlib, seaborn, kagglehub
- **Dev:** jupyterlab, ipykernel, ruff
