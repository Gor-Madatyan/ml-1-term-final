"""Fit a model on all of train and score it on the test split.

    uv run final-test

The model was chosen by cross-validation on train. Do not use these scores to choose
or tune anything, otherwise the test split stops being a fair check.
"""

from collections.abc import Callable

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.models import MODELS
from src.preprocessing import load_split


def final_test(build_model: Callable[[], Pipeline]) -> None:
    """Fit the model from `build_model` on train and print its test results."""
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    model = build_model().fit(X_train, y_train)
    predicted = model.predict(X_test)

    scores = pd.Series(
        {
            "accuracy": accuracy_score(y_test, predicted),
            "f1": f1_score(y_test, predicted),
            "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        }
    )
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    counts = pd.Series(
        {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        }
    )
    result = pd.concat([scores.round(4).astype(str), counts.astype(str)])
    print(result.to_string())

    wrong = y_test != predicted
    by_wifi = wrong.groupby(X_test["Inflight wifi service"]).agg(
        ["size", "sum", "mean"]
    )
    by_wifi.columns = ["passengers", "errors", "error_rate"]
    print("\nErrors by wifi rating\n", by_wifi.round(4).to_string(), sep="")

    # Only the tree models have importances; logistic regression and KNN do not.
    if hasattr(model[-1], "feature_importances_"):
        names = [n.split("__")[1] for n in model[0].get_feature_names_out()]
        importance = pd.Series(model[-1].feature_importances_, index=names)
        print("\nMost important features")
        print(importance.sort_values(ascending=False).head(8).round(3).to_string())


def main() -> None:
    # Or: "decision_tree", "logistic_regression", "knn"
    final_test(MODELS["random_forest"])


if __name__ == "__main__":
    main()
