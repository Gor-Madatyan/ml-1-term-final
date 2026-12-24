"""Fit the final random forest on all train rows and save it for the API.

    uv run --group api python -m backend.train

Does nothing if the saved model already matches the current code, data and
scikit-learn version. The dataset is downloaded if it is missing.
"""

import hashlib
import os
from pathlib import Path

import joblib
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from backend.schemas import FIELDS
from src import download_data, evaluation, preprocessing
from src.models import random_forest
from src.preprocessing import RAW_DIR, load_split

ARTIFACT = Path(
    os.environ.get(
        "MODEL_PATH", RAW_DIR.parents[1] / "artifacts" / "random_forest.joblib"
    )
)
SAMPLE_SIZE = 1000  # real test passengers the frontend can load


def fingerprint() -> str:
    digest = hashlib.sha256(sklearn.__version__.encode())
    sources = [m.__file__ for m in (evaluation, preprocessing, random_forest)]
    for path in [__file__, *sources, RAW_DIR / "train.csv", RAW_DIR / "test.csv"]:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def main() -> None:
    if not all((RAW_DIR / f"{name}.csv").exists() for name in ("train", "test")):
        download_data.main()

    current = fingerprint()
    if ARTIFACT.exists():
        try:
            if joblib.load(ARTIFACT)["fingerprint"] == current:
                print("Saved model is up to date:", ARTIFACT)
                return
        except Exception as error:  # noqa: BLE001 - unreadable for any reason: refit
            print("Ignoring saved model:", error)

    print("Fitting the random forest on all train rows...", flush=True)
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    model = random_forest.build_model()
    # Parallel fitting gives the same trees, only faster.
    model.set_params(randomforestclassifier__n_jobs=-1).fit(X_train, y_train)

    probability = model.predict_proba(X_test)[:, 1]
    predicted = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel().tolist()
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
        "roc_auc": roc_auc_score(y_test, probability),
        "test_rows": len(y_test),
        "train_rows": len(y_train),
        "confusion": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        },
    }
    sample = X_test.sample(SAMPLE_SIZE, random_state=evaluation.SEED)
    passengers = [
        {"passenger": passenger, "satisfied": bool(satisfied)}
        for passenger, satisfied in zip(
            sample.rename(columns=FIELDS).to_dict("records"), y_test.loc[sample.index]
        )
    ]

    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    partial = ARTIFACT.with_suffix(".partial")
    joblib.dump(
        {
            "fingerprint": current,
            "model": model,
            "metrics": metrics,
            "passengers": passengers,
        },
        partial,
        compress=3,
    )
    partial.replace(ARTIFACT)
    print(f"Test accuracy {metrics['accuracy']:.4f}. Saved to {ARTIFACT}")


if __name__ == "__main__":
    main()
