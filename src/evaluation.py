"""Shared scoring, so every model is judged on the same folds and metrics."""

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold, cross_validate

SEED = 0
METRICS = ["accuracy", "f1", "roc_auc"]


def make_cv() -> StratifiedKFold:
    """Fixed folds, so scores of different models compare fold by fold."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def evaluate(
    pipeline: BaseEstimator, X: pd.DataFrame, y: pd.Series, n_jobs: int = -1
) -> pd.DataFrame:
    """Cross-validate a full pipeline; return one row of scores per fold.

    `n_jobs` is the number of folds run in parallel (-1: one per CPU core).
    """
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=make_cv(),
        scoring=METRICS,
        return_train_score=True,
        n_jobs=n_jobs,
        error_score="raise",
    )
    return pd.DataFrame(
        {
            "fold": range(len(scores["fit_time"])),
            **{m: scores[f"test_{m}"] for m in METRICS},
            "train_accuracy": scores["train_accuracy"],
            "fit_seconds": scores["fit_time"],
        }
    )
