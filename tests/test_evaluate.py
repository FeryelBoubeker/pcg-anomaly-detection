"""Tests for src.evaluate (metrics, threshold selection, bootstrap)."""

import math

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score as sk_f1, precision_score

from src.evaluate import (
    ConfusionCounts,
    bootstrap_confidence_interval,
    confusion_counts,
    evaluate_by_group,
    evaluate_predictions,
    f1_score,
    modified_accuracy,
    precision,
    predict_labels,
    roc_auc,
    select_threshold,
    sensitivity,
    specificity,
)


def test_confusion_counts_simple_case():
    counts = confusion_counts(np.array([1, 1, 1, 0, 0]), np.array([1, 0, 1, 1, 0]))
    assert counts == ConfusionCounts(true_positives=2, false_negatives=1, false_positives=1, true_negatives=1)
    assert sensitivity(counts) == pytest.approx(2 / 3)
    assert specificity(counts) == pytest.approx(1 / 2)
    assert modified_accuracy(counts) == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_metrics_match_scikit_learn_on_random_data():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y_true = rng.integers(0, 2, 200)
        y_pred = rng.integers(0, 2, 200)
        counts = confusion_counts(y_true, y_pred)
        assert modified_accuracy(counts) == pytest.approx(balanced_accuracy_score(y_true, y_pred))
        assert precision(counts) == pytest.approx(precision_score(y_true, y_pred))
        assert f1_score(counts) == pytest.approx(sk_f1(y_true, y_pred))


def test_undefined_metrics_are_nan():
    only_normals = ConfusionCounts(0, 0, 3, 7)
    assert math.isnan(sensitivity(only_normals))
    assert math.isnan(modified_accuracy(only_normals))
    assert math.isnan(precision(ConfusionCounts(0, 5, 0, 5)))


def test_confusion_counts_rejects_bad_input():
    with pytest.raises(ValueError):
        confusion_counts(np.array([1, 0, -1]), np.array([1, 0, 0]))
    with pytest.raises(ValueError):
        confusion_counts(np.array([1, 0]), np.array([1, 0, 0]))


def test_predict_labels_uses_greater_or_equal():
    np.testing.assert_array_equal(predict_labels([0.2, 0.5, 0.7], 0.5), [0, 1, 1])


def test_select_threshold_separable_data_gives_midpoint():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = select_threshold(y, s)
    assert t == pytest.approx(0.55)
    assert modified_accuracy(confusion_counts(y, predict_labels(s, t))) == 1


def test_select_threshold_is_optimal_among_all_candidates():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = y * 0.5 + rng.normal(size=300)
    t = select_threshold(y, s)
    best = modified_accuracy(confusion_counts(y, predict_labels(s, t)))
    brute = max(modified_accuracy(confusion_counts(y, predict_labels(s, c))) for c in np.unique(s))
    assert best == pytest.approx(brute)


def test_select_threshold_min_sensitivity():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300)
    s = y + rng.normal(size=300)
    t = select_threshold(y, s, min_sensitivity=0.95)
    assert sensitivity(confusion_counts(y, predict_labels(s, t))) >= 0.95
    with pytest.raises(ValueError):
        select_threshold(np.ones(5, dtype=int), np.arange(5.0))


def test_roc_auc_and_reports():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.35, 0.8])
    assert roc_auc(y, s) == pytest.approx(0.75)
    assert math.isnan(roc_auc(np.zeros(3, dtype=int), np.arange(3.0)))
    report = evaluate_predictions(y, s, 0.3)
    assert report["sensitivity"] == 1 and report["specificity"] == 0.5
    table = evaluate_by_group(y, s, 0.3, np.array(["a", "a", "b", "b"]))
    assert list(table.index) == ["all", "a", "b"]


def test_bootstrap_interval_contains_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    s = y + rng.normal(size=400)

    def metric(y_, s_):
        return modified_accuracy(confusion_counts(y_, predict_labels(s_, 0.5)))

    low, high = bootstrap_confidence_interval(y, s, metric, n_resamples=300, seed=0)
    assert low < metric(y, s) < high
    assert (low, high) == bootstrap_confidence_interval(y, s, metric, n_resamples=300, seed=0)
