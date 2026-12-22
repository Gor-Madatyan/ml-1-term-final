"""Minimal preprocessing shared by every baseline model.

Deliberately simple: drop redundant columns, fill missing values with the most
frequent value, one-hot encode categoricals, standardize numerics. The only option
is one-hot ratings, which the linear baseline needs to avoid clear underfitting.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TARGET = "satisfaction"
POSITIVE_CLASS = "satisfied"

DROP = [
    "Unnamed: 0",  # row counter
    "id",  # unique row identifier
    "Arrival Delay in Minutes",  # 96.5% correlated with departure delay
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


def load_split(name: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load the raw `train` or `test` split as (X, y), with y = 1 for satisfied.

    A rating of 0 means "not applicable", so it becomes NaN here and is filled by
    the imputer in `make_preprocessor`.
    """
    df = pd.read_csv(RAW_DIR / f"{name}.csv")
    y = (df[TARGET] == POSITIVE_CLASS).astype(int)
    X = df.drop(columns=[*DROP, TARGET])
    X[RATINGS] = X[RATINGS].replace(0, np.nan)
    return X, y


def make_preprocessor(onehot_ratings: bool = False) -> ColumnTransformer:
    """Unfitted transformer; fit it inside a pipeline so CV folds don't leak.

    With `onehot_ratings`, each rating score gets its own column instead of sharing
    one linear scale. Linear models need this: satisfaction jumps at certain scores
    rather than rising evenly. The information given to the model stays the same.
    """
    categorical: Pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
    )
    numeric: Pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"), StandardScaler()
    )
    if not onehot_ratings:
        return ColumnTransformer(
            [("cat", categorical, CATEGORICAL), ("num", numeric, NUMERIC + RATINGS)]
        )
    ratings: Pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("cat", categorical, CATEGORICAL),
            ("num", numeric, NUMERIC),
            ("rating", ratings, RATINGS),
        ]
    )
