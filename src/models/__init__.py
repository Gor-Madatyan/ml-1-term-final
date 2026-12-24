"""The tuned models, one file each. Every file exports `build_model()`."""

from src.models import decision_tree, knn, logistic_regression, random_forest

MODELS = {
    "random_forest": random_forest.build_model,
    "logistic_regression": logistic_regression.build_model,
    "decision_tree": decision_tree.build_model,
    "knn": knn.build_model,
}
