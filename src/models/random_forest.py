"""Tuned random forest, the final model of the project."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from src.evaluation import SEED
from src.preprocessing import make_preprocessor


def build_model() -> Pipeline:
    """Unfitted pipeline: raw features in, predictions out.

    The trees are fully grown (no leaf limit): each one memorizes its training rows,
    but averaging them cancels most of that.
    """
    return make_pipeline(
        make_preprocessor(),
        RandomForestClassifier(
            n_estimators=200,
            criterion="entropy",
            max_features=0.5,  # half the features at each split; the default is sqrt
            random_state=SEED,
        ),
    )
