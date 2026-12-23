"""Minimal preprocessing shared by every baseline model.

Deliberately simple: drop redundant columns, one-hot encode categoricals,
standardize numerics. Nothing is imputed: the only column with missing values
(arrival delay) is dropped, and a rating of 0 ("not applicable") stays 0.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluation import SEED

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TARGET = "satisfaction"
POSITIVE_CLASS = "satisfied"

DROP = [
    "Unnamed: 0",  # row counter
    "id",  # unique row identifier
    "Arrival Delay in Minutes",  # has missing values; 96.5% correlated with departure delay
]
CATEGORICAL = ["Gender", "Customer Type", "Type of Travel", "Class"]
NUMERIC = ["Age", "Flight Distance", "Departure Delay in Minutes"]
RATINGS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]


def load_split(name: str, n_rows: int | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load the raw `train` or `test` split as (X, y), with y = 1 for satisfied.

    Pass `n_rows` to get a random sample of that many rows with the same class
    balance (always the same rows for the same `n_rows`). By default all rows are
    loaded.
    """
    df = pd.read_csv(RAW_DIR / f"{name}.csv")
    if n_rows is not None:
        df, _ = train_test_split(
            df, train_size=n_rows, stratify=df[TARGET], random_state=SEED
        )
    y = (df[TARGET] == POSITIVE_CLASS).astype(int)
    X = df.drop(columns=[*DROP, TARGET])
    return X, y


def make_preprocessor() -> ColumnTransformer:
    """Unfitted transformer; fit it inside a pipeline so CV folds don't leak."""
    categorical = OneHotEncoder(
        drop="if_binary", handle_unknown="ignore", sparse_output=False
    )
    return ColumnTransformer(
        [
            ("cat", categorical, CATEGORICAL),
            ("num", StandardScaler(), NUMERIC + RATINGS),
        ]
    )
