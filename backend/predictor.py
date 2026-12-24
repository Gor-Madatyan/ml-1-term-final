"""Everything the API asks of the fitted forest: votes, what-ifs and tree paths."""

import math
from itertools import pairwise
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.schemas import FIELDS, RATING_COLUMNS, Passenger
from src.preprocessing import CATEGORICAL


class Predictor:
    def __init__(self, artifact: Path):
        saved = joblib.load(artifact)
        self.metrics = saved["metrics"]
        self.passengers = saved["passengers"]
        self.preprocessor, self.forest = saved["model"]
        self.trees = self.forest.estimators_
        self.columns = self._describe_columns()

    def _describe_columns(self) -> list[dict]:
        """For each model input: its kind, API field, and how to undo the scaling."""
        numeric = self.preprocessor.named_transformers_["num"]
        flags = self.preprocessor.named_transformers_["is_0"][-1]
        described = []
        for name in self.preprocessor.get_feature_names_out():
            kind, column = name.split("__", 1)
            if kind == "cat":
                source = next(c for c in CATEGORICAL if column.startswith(f"{c}_"))
                category = column.removeprefix(f"{source}_")
                described.append(
                    {"kind": kind, "field": FIELDS[source], "category": category}
                )
                continue
            scaler = numeric if kind == "num" else flags
            source = column.removesuffix("_is_0")
            i = list(scaler.feature_names_in_).index(column)
            described.append(
                {
                    "kind": kind,
                    "field": FIELDS[source],
                    "mean": scaler.mean_[i],
                    "scale": scaler.scale_[i],
                }
            )
        return described

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(X).astype(np.float32)

    def _tree_probabilities(self, X: pd.DataFrame) -> np.ndarray:
        """P(satisfied) with one row per passenger and one column per tree."""
        inputs = self._transform(X)
        return np.column_stack(
            [tree.predict_proba(inputs, check_input=False)[:, 1] for tree in self.trees]
        )

    def predict(self, passenger: Passenger) -> dict:
        """Score the passenger, plus every version of them with one rating changed."""
        base = passenger.to_frame()
        variants = [
            (field, column, value)
            for field, column in RATING_COLUMNS.items()
            for value in range(1, 6)
            if value != getattr(passenger, field)
        ]
        X = pd.concat([base] * (len(variants) + 1), ignore_index=True)
        for row, (_, column, value) in enumerate(variants, start=1):
            X.loc[row, column] = value

        by_tree = self._tree_probabilities(X)
        probabilities = by_tree.mean(axis=1)
        votes = by_tree[0] > 0.5

        changes: dict[str, list[dict]] = {}
        for (field, _, value), p in zip(variants, probabilities[1:]):
            changes.setdefault(field, []).append(
                {"field": field, "value": value, "probability": float(p)}
            )
        return {
            "probability": float(probabilities[0]),
            "satisfied": bool(probabilities[0] > 0.5),
            "votes": votes.tolist(),
            "best_changes": sorted(
                (max(c, key=lambda v: v["probability"]) for c in changes.values()),
                key=lambda v: -v["probability"],
            ),
            "worst_changes": sorted(
                (min(c, key=lambda v: v["probability"]) for c in changes.values()),
                key=lambda v: v["probability"],
            ),
        }

    def tree_path(self, index: int, passenger: Passenger) -> dict:
        """The questions one tree asks about this passenger, from root to leaf."""
        inputs = self._transform(passenger.to_frame())
        tree = self.trees[index].tree_
        nodes = tree.decision_path(inputs).indices
        share = tree.value[:, 0, 1] / tree.value[:, 0].sum(axis=1)
        steps = []
        for node, child in pairwise(nodes):
            above = bool(child == tree.children_right[node])
            step = self._describe_split(
                self.columns[tree.feature[node]], tree.threshold[node], above
            )
            steps.append({**step, "satisfied_share": float(share[child])})
        leaf = nodes[-1]
        return {
            "tree": index,
            "satisfied": bool(share[leaf] > 0.5),
            "start_share": float(share[0]),
            "leaf_passengers": int(tree.n_node_samples[leaf]),
            "steps": steps,
        }

    @staticmethod
    def _describe_split(column: dict, threshold: float, above: bool) -> dict:
        """Turn a split on a transformed column into a condition on the raw value."""
        field = column["field"]
        if column["kind"] == "cat":
            return {
                "field": field,
                "op": "is" if above else "is_not",
                "value": column["category"],
            }
        if column["kind"] == "is_0":
            return {"field": field, "op": "is" if above else "is_not", "value": 0}
        # Raw values are whole numbers, so "> 3.5" reads as "4 or more".
        raw = math.floor(threshold * column["scale"] + column["mean"])
        if above:
            return {"field": field, "op": "at_least", "value": raw + 1}
        return {"field": field, "op": "at_most", "value": raw}

    def importance(self) -> list[dict]:
        """Feature importances, with derived columns added back to their feature."""
        totals: dict[str, float] = {}
        for column, value in zip(self.columns, self.forest.feature_importances_):
            totals[column["field"]] = totals.get(column["field"], 0) + float(value)
        return [
            {"field": field, "importance": value}
            for field, value in sorted(totals.items(), key=lambda item: -item[1])
        ]
