"""Minimal preprocessing shared by every baseline model.

Deliberately simple: drop redundant columns, one-hot encode categoricals,
standardize numerics. Nothing is imputed: the only column with missing values
(arrival delay) is dropped. A rating of 0 means "not applicable", so ratings where
that is common get an extra "is 0" column; the rating itself stays as it is.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.evaluation import SEED

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TARGET = "satisfaction"
POSITIVE_CLASS = "satisfied"

DROP = [
    "Unnamed: 0",  # row counter
    "id",  # unique row identifier
    "Arrival Delay in Minutes",  # has missing values; 96.5% correlated with departure delay
    "Gender",  # almost no relationship to the target (42.7% vs 43.9% satisfied)
]
CATEGORICAL = ["Customer Type", "Type of Travel", "Class"]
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
# Ratings with more than 100 zeros in the train split; the others have at most 14.
ZERO_FLAGS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Food and drink",
    "Online boarding",
    "Leg room service",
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


def flag_zeros(ratings: pd.DataFrame) -> pd.DataFrame:
    """One 0/1 column per rating: 1 where the rating is 0 ("not applicable")."""
    return (ratings == 0).astype(float).add_suffix("_is_0")


def flag_names(_, names) -> list[str]:
    return [f"{name}_is_0" for name in names]


def make_preprocessor() -> ColumnTransformer:
    """Unfitted transformer; fit it inside a pipeline so CV folds don't leak."""
    categorical = OneHotEncoder(
        drop="if_binary", handle_unknown="ignore", sparse_output=False
    )
    # Scaled, so that penalties and distances do not underrate these rare columns.
    zero_flags = make_pipeline(
        FunctionTransformer(flag_zeros, feature_names_out=flag_names),
        StandardScaler(),
    )
    return ColumnTransformer(
        [
            ("cat", categorical, CATEGORICAL),
            ("num", StandardScaler(), NUMERIC + RATINGS),
            ("is_0", zero_flags, ZERO_FLAGS),
        ]
    )
