"""Evaluation metrics for normal / abnormal PCG classification.

All metrics are computed per *recording*. Labels follow ``src.dataset``:
``LABEL_ABNORMAL`` (1) is the positive class and ``LABEL_NORMAL`` (0) the negative class.

The official metric of the PhysioNet/CinC 2016 challenge (in its simplified,
unweighted form) is the Modified Accuracy::

    MAcc = (Sensitivity + Specificity) / 2
"""

import math
from dataclasses import dataclass

import numpy as np

from src.dataset import LABEL_ABNORMAL, LABEL_NORMAL


@dataclass(frozen=True)
class ConfusionCounts:
    """The four outcomes of a binary decision (abnormal = positive class)."""

    true_positives: int   # abnormal recording, predicted abnormal (caught)
    false_negatives: int  # abnormal recording, predicted normal  (missed)
    false_positives: int  # normal recording,   predicted abnormal (false alarm)
    true_negatives: int   # normal recording,   predicted normal  (correctly cleared)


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


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> ConfusionCounts:
    """Count TP, FN, FP and TN from two arrays of 0/1 labels.

    Args:
        y_true: true labels, one per recording (``LABEL_ABNORMAL`` or ``LABEL_NORMAL``).
        y_pred: predicted labels, same length and encoding as ``y_true``.

    Raises:
        ValueError: if the arrays have different shapes or contain values
            other than ``LABEL_ABNORMAL`` / ``LABEL_NORMAL``.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred have different shapes: {y_true.shape} vs {y_pred.shape}"
        )
    for name, labels in (("y_true", y_true), ("y_pred", y_pred)):
        unexpected = set(np.unique(labels).tolist()) - {LABEL_ABNORMAL, LABEL_NORMAL}
        if unexpected:
            raise ValueError(f"{name} contains values other than 0/1: {sorted(unexpected)}")

    is_abnormal = y_true == LABEL_ABNORMAL
    predicted_abnormal = y_pred == LABEL_ABNORMAL
    return ConfusionCounts(
        true_positives=int(np.sum(is_abnormal & predicted_abnormal)),
        false_negatives=int(np.sum(is_abnormal & ~predicted_abnormal)),
        false_positives=int(np.sum(~is_abnormal & predicted_abnormal)),
        true_negatives=int(np.sum(~is_abnormal & ~predicted_abnormal)),
    )
