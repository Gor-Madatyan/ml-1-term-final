"""Tuned logistic regression on an extended feature set.

A linear model cannot bend or combine features on its own, so the pipeline builds
those columns for it. The lasso (L1) penalty then drops the ones it does not need.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline, make_union
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)

from src.preprocessing import CATEGORICAL, RATINGS, make_preprocessor

# Every rating is combined with each of these columns.
CROSS_WITH = [*CATEGORICAL, "Inflight wifi service", "Online boarding"]


def cross_ratings(X: pd.DataFrame, other: str) -> pd.DataFrame:
    """Join each rating with `other` into one category, such as "4|Business"."""
    return pd.DataFrame(
        {
            rating: X[rating].astype(str) + "|" + X[other].astype(str)
            for rating in RATINGS
            if rating != other
        }
    )


def one_hot() -> OneHotEncoder:
    """One column per category; categories with under 20 rows share one column."""
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=20)


def make_features() -> FeatureUnion:
    polynomial = make_pipeline(
        make_preprocessor(), PolynomialFeatures(2, include_bias=False)
    )
    levels_and_curves = ColumnTransformer(
        [
            ("rating_levels", one_hot(), RATINGS),
            ("curves", SplineTransformer(n_knots=6), ["Age", "Flight Distance"]),
        ]
    )
    crosses = [
        make_pipeline(
            FunctionTransformer(cross_ratings, kw_args={"other": other}), one_hot()
        )
        for other in CROSS_WITH
    ]
    return make_union(polynomial, levels_and_curves, *crosses)


def build_model() -> Pipeline:
    """Unfitted pipeline: raw features in, predictions out."""
    return make_pipeline(
        make_features(),
        StandardScaler(),  # so that the penalty treats all columns equally
        LogisticRegression(l1_ratio=1, solver="newton-cd", alpha=10),
    )
