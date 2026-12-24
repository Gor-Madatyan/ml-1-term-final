"""Tuned decision tree, the simpler alternative to the forest."""

from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.evaluation import SEED
from src.preprocessing import make_preprocessor


def build_model(ccp_alpha: float = 0.0001) -> Pipeline:
    """Unfitted pipeline: raw features in, predictions out.

    `ccp_alpha` removes the splits that do not pay off. The best value depends on the
    number of rows: 0.0001 suits the full train split, 0.0005 the 20,000-row sample.
    """
    return make_pipeline(
        make_preprocessor(),
        DecisionTreeClassifier(
            criterion="entropy", ccp_alpha=ccp_alpha, random_state=SEED
        ),
    )
