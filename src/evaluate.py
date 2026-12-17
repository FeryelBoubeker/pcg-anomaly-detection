"""Evaluation metrics for normal / abnormal PCG classification.

All metrics are computed per *recording*. Labels follow ``src.dataset``:
``LABEL_ABNORMAL`` (1) is the positive class and ``LABEL_NORMAL`` (0) the negative class.

The official metric of the PhysioNet/CinC 2016 challenge (in its simplified,
unweighted form) is the Modified Accuracy::

    MAcc = (Sensitivity + Specificity) / 2

Typical use (never choose the threshold on the test set)::

    threshold = select_threshold(y_val, scores_val)            # validation only
    results = evaluate_predictions(y_test, scores_test, threshold)
    per_database = evaluate_by_group(y_test, scores_test, threshold, test_databases)

Here a *score* is the model's output for one recording, e.g. the predicted
probability of "abnormal". A recording is predicted abnormal when its
score is >= the threshold.
"""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.dataset import LABEL_ABNORMAL, LABEL_NORMAL


@dataclass(frozen=True)
class ConfusionCounts:
    """The four outcomes of a binary decision (abnormal = positive class)."""

    true_positives: int   # abnormal recording, predicted abnormal (caught)
    false_negatives: int  # abnormal recording, predicted normal  (missed)
    false_positives: int  # normal recording,   predicted abnormal (false alarm)
    true_negatives: int   # normal recording,   predicted normal  (correctly cleared)


# --------------------------------------------------------------------------- #
# Metrics computed from the four counts
# --------------------------------------------------------------------------- #


def sensitivity(counts: ConfusionCounts) -> float:
    """Fraction of abnormal recordings that are predicted abnormal.

    Sensitivity = TP / (TP + FN)

    Returns ``nan`` when there is no abnormal recording (TP + FN == 0),
    because the ratio is undefined.
    """
    n_abnormal = counts.true_positives + counts.false_negatives
    if n_abnormal == 0:
        return math.nan
    return counts.true_positives / n_abnormal


def specificity(counts: ConfusionCounts) -> float:
    """Fraction of normal recordings that are predicted normal.

    Specificity = TN / (TN + FP)

    Returns ``nan`` when there is no normal recording (TN + FP == 0).
    """
    n_normal = counts.true_negatives + counts.false_positives
    if n_normal == 0:
        return math.nan
    return counts.true_negatives / n_normal


def modified_accuracy(counts: ConfusionCounts) -> float:
    """Modified Accuracy, the challenge metric: (sensitivity + specificity) / 2.

    Returns ``nan`` if either sensitivity or specificity is undefined.
    """
    return (sensitivity(counts) + specificity(counts)) / 2


def precision(counts: ConfusionCounts) -> float:
    """Fraction of "abnormal" predictions that are truly abnormal: TP / (TP + FP).

    Returns ``nan`` when nothing is predicted abnormal.
    """
    n_predicted_abnormal = counts.true_positives + counts.false_positives
    if n_predicted_abnormal == 0:
        return math.nan
    return counts.true_positives / n_predicted_abnormal


def f1_score(counts: ConfusionCounts) -> float:
    """Harmonic mean of precision and sensitivity: 2·TP / (2·TP + FP + FN).

    Returns ``nan`` when there is no abnormal recording and nothing is
    predicted abnormal (the score is then undefined).
    """
    denominator = 2 * counts.true_positives + counts.false_positives + counts.false_negatives
    if denominator == 0:
        return math.nan
    return 2 * counts.true_positives / denominator


# --------------------------------------------------------------------------- #
# From labels and scores to counts
# --------------------------------------------------------------------------- #


def _as_binary_labels(name: str, labels: Sequence[int] | np.ndarray) -> np.ndarray:
    """Convert to an array and check it only contains ``LABEL_ABNORMAL`` / ``LABEL_NORMAL``."""
    labels = np.asarray(labels)
    unexpected = set(np.unique(labels).tolist()) - {LABEL_ABNORMAL, LABEL_NORMAL}
    if unexpected:
        raise ValueError(f"{name} contains values other than 0/1: {sorted(unexpected)}")
    return labels


def _as_labels_and_scores(
    y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate true labels and model scores, and return them as 1-D arrays."""
    y_true = _as_binary_labels("y_true", y_true)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.ndim != 1 or y_true.shape != y_score.shape:
        raise ValueError(
            f"y_true and y_score must be 1-D with the same length, "
            f"got shapes {y_true.shape} and {y_score.shape}"
        )
    if not np.all(np.isfinite(y_score)):
        raise ValueError("y_score contains nan or infinite values")
    return y_true, y_score


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> ConfusionCounts:
    """Count TP, FN, FP and TN from two arrays of 0/1 labels.

    Args:
        y_true: true labels, one per recording (``LABEL_ABNORMAL`` or ``LABEL_NORMAL``).
        y_pred: predicted labels, same length and encoding as ``y_true``.

    Raises:
        ValueError: if the arrays have different shapes or contain values
            other than ``LABEL_ABNORMAL`` / ``LABEL_NORMAL``.
    """
    y_true = _as_binary_labels("y_true", y_true)
    y_pred = _as_binary_labels("y_pred", y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred have different shapes: {y_true.shape} vs {y_pred.shape}"
        )

    is_abnormal = y_true == LABEL_ABNORMAL
    predicted_abnormal = y_pred == LABEL_ABNORMAL
    return ConfusionCounts(
        true_positives=int(np.sum(is_abnormal & predicted_abnormal)),
        false_negatives=int(np.sum(is_abnormal & ~predicted_abnormal)),
        false_positives=int(np.sum(~is_abnormal & predicted_abnormal)),
        true_negatives=int(np.sum(~is_abnormal & ~predicted_abnormal)),
    )


def predict_labels(y_score: Sequence[float] | np.ndarray, threshold: float) -> np.ndarray:
    """Turn scores into labels: abnormal if ``score >= threshold``, normal otherwise."""
    return np.where(np.asarray(y_score) >= threshold, LABEL_ABNORMAL, LABEL_NORMAL)


# --------------------------------------------------------------------------- #
# Threshold selection (validation data only!)
# --------------------------------------------------------------------------- #


def select_threshold(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    min_sensitivity: float | None = None,
) -> float:
    """Choose the decision threshold on VALIDATION data.

    Only thresholds that change at least one decision are worth trying, so the
    candidates are the midpoints between consecutive distinct scores. A midpoint
    is the middle of the range of thresholds that all give the same decisions,
    which leaves the largest safety margin when the test scores differ slightly
    from the validation scores. Thresholds that put every recording in the
    same class ("refer everyone" / "refer no one") are not considered.

    Args:
        y_true: true validation labels.
        y_score: model scores on the validation recordings.
        min_sensitivity: ``None`` (default) maximises MAcc. A value such as
            ``0.9`` instead keeps only the thresholds reaching that sensitivity
            and, among them, maximises specificity (screening operating point).

    Returns:
        The threshold. If several candidates are equally good, the middle one
        (by position) is returned.

    Raises:
        ValueError: if a class is missing, if all scores are identical, or if
            no threshold reaches ``min_sensitivity``.
    """
    y_true, y_score = _as_labels_and_scores(y_true, y_score)
    is_abnormal = y_true == LABEL_ABNORMAL
    if is_abnormal.all() or not is_abnormal.any():
        raise ValueError("Threshold selection needs both abnormal and normal recordings")

    distinct_scores = np.unique(y_score)  # sorted ascending
    if len(distinct_scores) < 2:
        raise ValueError("All scores are identical: no threshold can separate the classes")
    candidates = (distinct_scores[:-1] + distinct_scores[1:]) / 2

    # For each candidate threshold t, count recordings with score >= t, per class.
    # np.searchsorted on a sorted array returns how many scores are < t.
    abnormal_scores = np.sort(y_score[is_abnormal])
    normal_scores = np.sort(y_score[~is_abnormal])
    true_positives = len(abnormal_scores) - np.searchsorted(abnormal_scores, candidates)
    false_positives = len(normal_scores) - np.searchsorted(normal_scores, candidates)
    sensitivities = true_positives / len(abnormal_scores)
    specificities = 1 - false_positives / len(normal_scores)

    if min_sensitivity is None:
        objective = (sensitivities + specificities) / 2  # MAcc for every candidate
        allowed = np.ones_like(objective, dtype=bool)
    else:
        objective = specificities
        allowed = sensitivities >= min_sensitivity
        if not allowed.any():
            raise ValueError(
                f"No threshold reaches sensitivity {min_sensitivity} "
                f"(maximum reachable: {sensitivities.max():.3f})"
            )

    best_value = objective[allowed].max()
    best_indices = np.flatnonzero(allowed & np.isclose(objective, best_value))
    return float(candidates[best_indices[len(best_indices) // 2]])


# --------------------------------------------------------------------------- #
# Threshold-free metrics
# --------------------------------------------------------------------------- #


def roc_auc(y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    """Area under the ROC curve: probability that a random abnormal recording
    gets a higher score than a random normal one (0.5 = chance, 1 = perfect).

    Returns ``nan`` if only one class is present.
    """
    y_true, y_score = _as_labels_and_scores(y_true, y_score)
    if len(np.unique(y_true)) < 2:
        return math.nan
    return float(roc_auc_score(y_true, y_score))


def average_precision(
    y_true: Sequence[int] | np.ndarray, y_score: Sequence[float] | np.ndarray
) -> float:
    """Average precision, scikit-learn's summary of the precision-recall curve
    (an estimate of PR-AUC). Its chance level equals the share of abnormal
    recordings, so it is informative when abnormal recordings are rare.

    Returns ``nan`` if there is no abnormal recording.
    """
    y_true, y_score = _as_labels_and_scores(y_true, y_score)
    if not np.any(y_true == LABEL_ABNORMAL):
        return math.nan
    return float(average_precision_score(y_true, y_score))


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Compute every metric for one set of recordings at a fixed threshold.

    Returns a flat dictionary (easy to turn into a DataFrame row or to log).
    """
    y_true, y_score = _as_labels_and_scores(y_true, y_score)
    counts = confusion_counts(y_true, predict_labels(y_score, threshold))
    return {
        "n_recordings": len(y_true),
        "n_abnormal": int(np.sum(y_true == LABEL_ABNORMAL)),
        "threshold": threshold,
        "macc": modified_accuracy(counts),
        "sensitivity": sensitivity(counts),
        "specificity": specificity(counts),
        "precision": precision(counts),
        "f1": f1_score(counts),
        "roc_auc": roc_auc(y_true, y_score),
        "average_precision": average_precision(y_true, y_score),
        "true_positives": counts.true_positives,
        "false_negatives": counts.false_negatives,
        "false_positives": counts.false_positives,
        "true_negatives": counts.true_negatives,
    }


def evaluate_by_group(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    threshold: float,
    groups: Sequence | np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Metrics for every group (e.g. database or signal quality) plus a row ``"all"``.

    Args:
        groups: one group value per recording, aligned with ``y_true``,
            e.g. ``metadata["database"]`` or ``metadata["is_good_quality"]``.
    """
    y_true, y_score = _as_labels_and_scores(y_true, y_score)
    groups = np.asarray(groups)
    if groups.shape != y_true.shape:
        raise ValueError(f"groups has shape {groups.shape}, expected {y_true.shape}")

    rows = {"all": evaluate_predictions(y_true, y_score, threshold)}
    for group in sorted(np.unique(groups).tolist()):
        in_group = groups == group
        rows[str(group)] = evaluate_predictions(y_true[in_group], y_score[in_group], threshold)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("group")


def bootstrap_confidence_interval(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of ``metric(y_true, y_score)``.

    The recordings are resampled with replacement *within each class*
    (stratified bootstrap), so every resample keeps the original numbers of
    abnormal and normal recordings and sensitivity / specificity stay defined.

    Example (MAcc at a threshold chosen on validation data)::

        def macc_at_threshold(y, s):
            return modified_accuracy(confusion_counts(y, predict_labels(s, threshold)))

        low, high = bootstrap_confidence_interval(y_test, scores_test, macc_at_threshold)
    """
    y_true, y_score = _as_labels_and_scores(y_true, y_score)
    statistics = np.array(
        [
            metric(y_true[resampled], y_score[resampled])
            for resampled in stratified_bootstrap_indices(y_true, n_resamples, seed)
        ]
    )
    return percentile_interval(statistics, confidence)


def stratified_bootstrap_indices(
    y_true: Sequence[int] | np.ndarray, n_resamples: int = 1000, seed: int = 0
) -> Iterator[np.ndarray]:
    """Yield ``n_resamples`` arrays of row indices drawn with replacement *within each class*.

    Re-using the same indices for several models gives a *paired* bootstrap
    (all models are evaluated on the same resampled recordings), which is the
    right way to compare two models on one test set.
    """
    y_true = _as_binary_labels("y_true", y_true)
    rng = np.random.default_rng(seed)
    class_indices = [np.flatnonzero(y_true == label) for label in (LABEL_ABNORMAL, LABEL_NORMAL)]
    class_indices = [indices for indices in class_indices if len(indices) > 0]
    for _ in range(n_resamples):
        yield np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in class_indices]
        )


def percentile_interval(statistics: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap statistics (``nan`` resamples are ignored)."""
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    tail = (1 - confidence) / 2 * 100
    low, high = np.nanpercentile(np.asarray(statistics, dtype=float), [tail, 100 - tail])
    return float(low), float(high)
