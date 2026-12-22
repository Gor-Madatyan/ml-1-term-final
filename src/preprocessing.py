"""Minimal preprocessing shared by every baseline model.

Deliberately simple: drop redundant columns, fill missing values with the most
frequent value, one-hot encode categoricals, standardize numerics. Options on top:
one-hot ratings (used by the linear baseline) and encodings that keep the "not
applicable" ratings visible to the model instead of hiding them behind the fill.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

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
# Ratings with 400+ "not applicable" answers in train; the others have 1-107.
NA_RATINGS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Online boarding",
    "Leg room service",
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


def _is_na(X: pd.DataFrame) -> pd.DataFrame:
    return X.isna().astype(float)


def _count_na(X: pd.DataFrame) -> pd.DataFrame:
    return X.isna().sum(axis=1).to_frame("n_na_ratings").astype(float)


def _flag_names(_, columns: Sequence[str]) -> list[str]:
    return [f"{c}_is_na" for c in columns]


def _count_name(*_) -> list[str]:
    return ["n_na_ratings"]


def make_preprocessor(
    onehot_ratings: bool = False,
    keep_zeros: bool = False,
    na_flags: Sequence[str] = (),
    na_count: bool = False,
) -> ColumnTransformer:
    """Unfitted transformer; fit it inside a pipeline so CV folds don't leak.

    onehot_ratings: give each rating score its own column instead of one linear
        scale. Linear models need this, because satisfaction jumps at some scores.
    keep_zeros: put "not applicable" ratings back as 0 instead of filling them with
        the most frequent score. With `onehot_ratings`, 0 becomes its own column.
    na_flags: ratings that get an extra `*_is_na` column.
    na_count: add `n_na_ratings`, the number of "not applicable" answers per row.
    """
    categorical: Pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
    )
    numeric: Pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"), StandardScaler()
    )
    ratings: Pipeline = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0)
        if keep_zeros
        else SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if onehot_ratings
        else StandardScaler(),
    )
    steps = [
        ("cat", categorical, CATEGORICAL),
        ("num", numeric, NUMERIC),
        ("rating", ratings, RATINGS),
    ]
    if na_flags:
        flags = FunctionTransformer(_is_na, feature_names_out=_flag_names)
        steps.append(("flag", flags, list(na_flags)))
    if na_count:
        count = make_pipeline(
            FunctionTransformer(_count_na, feature_names_out=_count_name),
            StandardScaler(),
        )
        steps.append(("count", count, RATINGS))
    return ColumnTransformer(steps)
