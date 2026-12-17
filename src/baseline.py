"""Classical baseline: hand-crafted features + scikit-learn classifiers.

For every fold of both split protocols, each classifier is fitted on the
training recordings only (feature scaling included, via a Pipeline), and
scores the validation and test recordings. The scores are saved with
``src.benchmark.save_predictions``, so the baseline is evaluated exactly like
the CNN.

Run ``python -m src.baseline`` (features are cached in
``data/processed/features.csv``).
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.benchmark import RESULTS_DIR, save_predictions
from src.dataset import load_metadata
from src.features import extract_feature_table, extract_features
from src.preprocessing import PROCESSED_DIR, load_processed_dataset
from src.splits import PROTOCOLS, SPLITS_DIR, load_folds

SEED = 42
FEATURES_PATH = PROCESSED_DIR / "features.csv"


def make_classifiers() -> dict[str, Pipeline]:
    """The three baseline classifiers (class weights compensate the 20 % abnormal rate)."""
    return {
        "baseline_logreg": make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
        ),
        "baseline_svm": make_pipeline(
            StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced")
        ),
        "baseline_rf": make_pipeline(
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            )
        ),
    }


def score(model: ClassifierMixin, features: pd.DataFrame) -> np.ndarray:
    """Continuous score, higher = more likely abnormal."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def load_or_compute_features(record_ids: list[str]) -> pd.DataFrame:
    if FEATURES_PATH.is_file():
        features = pd.read_csv(FEATURES_PATH, index_col="record_id", dtype={"record_id": str})
        if set(features.index) == set(record_ids):
            return features
    signals = load_processed_dataset()
    chunks = np.array_split(np.array(record_ids), 10)
    tables = Parallel(n_jobs=-1)(delayed(extract_feature_table)(signals, list(chunk)) for chunk in chunks)
    features = pd.concat(tables)
    features.to_csv(FEATURES_PATH)
    return features


def run_protocol(features: pd.DataFrame, labels: pd.Series, protocol: str) -> dict[str, pd.DataFrame]:
    """Fit every classifier on every fold; return the prediction table of each classifier."""
    folds = load_folds(SPLITS_DIR / f"{protocol}.csv")
    predictions: dict[str, list[pd.DataFrame]] = {name: [] for name in make_classifiers()}
    for fold in folds:
        x_train = features.loc[list(fold.train_ids)]
        y_train = labels.loc[list(fold.train_ids)]
        for name, model in make_classifiers().items():
            model.fit(x_train, y_train)
            for role in ("val", "test"):
                ids = list(fold.ids(role))
                predictions[name].append(
                    pd.DataFrame(
                        {
                            "fold": fold.name,
                            "role": role,
                            "record_id": ids,
                            "label": labels.loc[ids].to_numpy(),
                            "score": score(model, features.loc[ids]),
                        }
                    )
                )
    return {name: pd.concat(tables, ignore_index=True) for name, tables in predictions.items()}


def measure_costs(features: pd.DataFrame, labels: pd.Series, signal: np.ndarray) -> pd.DataFrame:
    """Serialized size of each fitted classifier and feature-extraction time."""
    start = time.perf_counter()
    for _ in range(5):
        extract_features(signal)
    extraction_ms = (time.perf_counter() - start) / 5 * 1000
    rows = []
    for name, model in make_classifiers().items():
        model.fit(features, labels)
        rows.append(
            {
                "experiment": name,
                "model_bytes": len(pickle.dumps(model)),
                "feature_extraction_ms_per_recording": extraction_ms,
                "signal_duration_s": len(signal) / 1000,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hand-crafted feature baselines.")
    parser.parse_args()
    metadata = load_metadata().set_index("record_id")
    features = load_or_compute_features(list(metadata.index))
    labels = metadata["label"]
    for protocol in PROTOCOLS:
        for name, predictions in run_protocol(features, labels, protocol).items():
            print("saved", save_predictions(predictions, name, protocol))
    signal = np.asarray(load_processed_dataset()["a0001"])
    costs = measure_costs(features, labels, signal)
    RESULTS_DIR.mkdir(exist_ok=True)
    costs.to_csv(RESULTS_DIR / "baseline_costs.csv", index=False)
    print(costs)


if __name__ == "__main__":
    main()
