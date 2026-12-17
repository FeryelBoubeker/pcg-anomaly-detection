"""One evaluation procedure shared by every experiment.

Every method (hand-crafted baseline, CNN, compressed CNN, ...) only has to
produce a *score* per recording for the validation and test recordings of
each fold. This module stores those scores and turns them into results, so
all methods are compared under exactly the same rules:

* the decision threshold of a fold is chosen on that fold's **validation**
  recordings only (``select_threshold``, maximising MAcc);
* the test recordings are scored with that frozen threshold;
* for ``stratified_holdout_cv`` the 5 fold models are all evaluated on the same
  locked test set: we report the mean (and standard deviation) over folds, and
  a bootstrap confidence interval obtained by resampling the test recordings;
* two methods are compared with a *paired* bootstrap (same resampled test
  recordings for both).

Prediction files: ``results/predictions/<experiment>__<protocol>.csv`` with
columns ``fold, role, record_id, label, score``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import PROJECT_ROOT
from src.evaluate import (
    confusion_counts,
    evaluate_by_group,
    evaluate_predictions,
    modified_accuracy,
    percentile_interval,
    predict_labels,
    select_threshold,
    stratified_bootstrap_indices,
)

RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
PREDICTION_COLUMNS = ["fold", "role", "record_id", "label", "score"]
EVALUATED_ROLES = ("val", "test")
N_BOOTSTRAP = 2000


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #


def predictions_path(experiment: str, protocol: str, directory: Path = PREDICTIONS_DIR) -> Path:
    return Path(directory) / f"{experiment}__{protocol}.csv"


def save_predictions(
    predictions: pd.DataFrame, experiment: str, protocol: str, directory: Path = PREDICTIONS_DIR
) -> Path:
    """Validate and save one experiment's scores (all folds of one protocol)."""
    missing = set(PREDICTION_COLUMNS) - set(predictions.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    if not set(predictions["role"]) <= set(EVALUATED_ROLES):
        raise ValueError(f"Roles must be in {EVALUATED_ROLES}, got {set(predictions['role'])}")
    if predictions.duplicated(["fold", "role", "record_id"]).any():
        raise ValueError("A recording is scored twice for the same fold and role")
    if not np.all(np.isfinite(predictions["score"].to_numpy(dtype=float))):
        raise ValueError("Scores contain nan or infinite values")
    path = predictions_path(experiment, protocol, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions[PREDICTION_COLUMNS].sort_values(["fold", "role", "record_id"]).to_csv(path, index=False)
    return path


def load_predictions(experiment: str, protocol: str, directory: Path = PREDICTIONS_DIR) -> pd.DataFrame:
    return pd.read_csv(predictions_path(experiment, protocol, directory), dtype={"record_id": str})


# --------------------------------------------------------------------------- #
# Per-fold evaluation
# --------------------------------------------------------------------------- #


def fold_thresholds(predictions: pd.DataFrame) -> dict[str, float]:
    """Threshold of every fold, chosen on its validation recordings only."""
    thresholds = {}
    for fold, rows in predictions[predictions["role"] == "val"].groupby("fold", sort=False):
        thresholds[fold] = select_threshold(rows["label"].to_numpy(), rows["score"].to_numpy())
    return thresholds


def evaluate_folds(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per (fold, role) with every metric at the fold's validation threshold.

    The ``val`` rows are optimistic (the threshold was tuned on them); only the
    ``test`` rows are unbiased estimates.
    """
    thresholds = fold_thresholds(predictions)
    rows = []
    for (fold, role), group in predictions.groupby(["fold", "role"], sort=True):
        metrics = evaluate_predictions(group["label"].to_numpy(), group["score"].to_numpy(), thresholds[fold])
        rows.append({"fold": fold, "role": role, **metrics})
    return pd.DataFrame(rows)


def evaluate_test_by_group(
    predictions: pd.DataFrame, metadata: pd.DataFrame, group_column: str
) -> pd.DataFrame:
    """Test metrics per group (e.g. ``database`` or ``is_good_quality``), per fold."""
    thresholds = fold_thresholds(predictions)
    test = predictions[predictions["role"] == "test"].merge(
        metadata[["record_id", group_column]], on="record_id", validate="many_to_one"
    )
    tables = []
    for fold, rows in test.groupby("fold", sort=True):
        table = evaluate_by_group(
            rows["label"].to_numpy(), rows["score"].to_numpy(), thresholds[fold], rows[group_column].to_numpy()
        )
        tables.append(table.reset_index().assign(fold=fold))
    return pd.concat(tables, ignore_index=True)


# --------------------------------------------------------------------------- #
# Shared hold-out test set (stratified_holdout_cv): several fold models
# --------------------------------------------------------------------------- #


def _test_matrix(predictions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Labels ``(n,)``, scores ``(n_folds, n)`` and thresholds ``(n_folds,)`` on the shared test set."""
    test = predictions[predictions["role"] == "test"]
    scores = test.pivot(index="record_id", columns="fold", values="score").sort_index()
    if scores.isna().any().any():
        raise ValueError("The test set is not identical in every fold")
    labels = test.drop_duplicates("record_id").set_index("record_id").loc[scores.index, "label"].to_numpy()
    thresholds = fold_thresholds(predictions)
    folds = list(scores.columns)
    return labels, scores.to_numpy().T, np.array([thresholds[f] for f in folds]), folds


def _macc_per_fold(labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.array(
        [modified_accuracy(confusion_counts(labels, predict_labels(s, t))) for s, t in zip(scores, thresholds)]
    )


def summarize_shared_test(
    predictions: pd.DataFrame, n_resamples: int = N_BOOTSTRAP, seed: int = 0
) -> dict[str, float]:
    """Mean +- sd over fold models of the test metrics, and a 95 % bootstrap CI of the mean MAcc."""
    per_fold = evaluate_folds(predictions)
    test = per_fold[per_fold["role"] == "test"]
    val = per_fold[per_fold["role"] == "val"]
    labels, scores, thresholds, _ = _test_matrix(predictions)
    boot = np.array(
        [
            _macc_per_fold(labels[idx], scores[:, idx], thresholds).mean()
            for idx in stratified_bootstrap_indices(labels, n_resamples, seed)
        ]
    )
    low, high = percentile_interval(boot)
    summary = {"n_folds": len(test), "val_macc_mean": val["macc"].mean()}
    for metric in ("macc", "sensitivity", "specificity", "roc_auc", "average_precision", "f1"):
        summary[f"test_{metric}_mean"] = test[metric].mean()
        summary[f"test_{metric}_sd"] = test[metric].std(ddof=1)
    summary["test_macc_ci_low"], summary["test_macc_ci_high"] = low, high
    return summary


def paired_comparison(
    predictions_a: pd.DataFrame,
    predictions_b: pd.DataFrame,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict[str, float]:
    """Mean test-MAcc difference (B - A) over folds, with a paired bootstrap 95 % CI.

    Both experiments must cover the same folds and test recordings. Each
    bootstrap resample draws one set of test recordings and evaluates *both*
    methods on it, so recording-to-recording difficulty cancels out.
    """
    labels_a, scores_a, thr_a, folds_a = _test_matrix(predictions_a)
    labels_b, scores_b, thr_b, folds_b = _test_matrix(predictions_b)
    if folds_a != folds_b or not np.array_equal(labels_a, labels_b):
        raise ValueError("Paired comparison needs the same folds and the same test recordings")
    per_fold = _macc_per_fold(labels_b, scores_b, thr_b) - _macc_per_fold(labels_a, scores_a, thr_a)
    boot = np.array(
        [
            (_macc_per_fold(labels_b[i], scores_b[:, i], thr_b) - _macc_per_fold(labels_a[i], scores_a[:, i], thr_a)).mean()
            for i in stratified_bootstrap_indices(labels_a, n_resamples, seed)
        ]
    )
    low, high = percentile_interval(boot)
    return {
        "delta_macc_mean": float(per_fold.mean()),
        "delta_macc_ci_low": low,
        "delta_macc_ci_high": high,
        "folds_b_better": int(np.sum(per_fold > 0)),
        "folds_b_worse": int(np.sum(per_fold < 0)),
    }


# --------------------------------------------------------------------------- #
# Leave-one-database-out: one test database per fold
# --------------------------------------------------------------------------- #


def summarize_leave_one_database_out(predictions: pd.DataFrame) -> pd.DataFrame:
    """Test metrics of each held-out database plus their unweighted mean."""
    per_fold = evaluate_folds(predictions)
    test = per_fold[per_fold["role"] == "test"].set_index("fold")
    columns = ["n_recordings", "n_abnormal", "macc", "sensitivity", "specificity", "roc_auc"]
    table = test[columns].copy()
    table.loc["mean"] = table.mean()
    return table


def summarize_experiments(
    experiments: Sequence[str], protocol: str, directory: Path = PREDICTIONS_DIR
) -> pd.DataFrame:
    """One row per experiment with the shared-test summary (stratified_holdout_cv)."""
    rows = {name: summarize_shared_test(load_predictions(name, protocol, directory)) for name in experiments}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("experiment")
