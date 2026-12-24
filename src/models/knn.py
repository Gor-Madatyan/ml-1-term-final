"""Tuned k-nearest neighbors with weighted features."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from src.evaluation import SEED
from src.preprocessing import make_preprocessor


class ImportanceWeighter(TransformerMixin, BaseEstimator):
    """Multiply each feature by its importance in a small random forest.

    Without this, every feature counts equally in the distance, even the weak ones.
    The importances are learned in `fit`, so CV folds do not leak.
    """

    def fit(self, X, y):
        forest = RandomForestClassifier(min_samples_leaf=5, random_state=SEED)
        self.weights_ = forest.fit(X, y).feature_importances_
        return self

    def transform(self, X):
        return np.asarray(X) * self.weights_


def build_model() -> Pipeline:
    """Unfitted pipeline: raw features in, predictions out."""
    return make_pipeline(
        make_preprocessor(),
        ImportanceWeighter(),
        # p=1 is the Manhattan distance; closer neighbors get a larger vote.
        KNeighborsClassifier(n_neighbors=11, p=1, weights="distance"),
    )
