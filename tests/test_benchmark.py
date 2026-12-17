"""Tests for src.benchmark (shared evaluation procedure)."""

import numpy as np
import pandas as pd
import pytest

from src.benchmark import (
    evaluate_folds,
    fold_thresholds,
    load_predictions,
    paired_comparison,
    save_predictions,
    summarize_shared_test,
)


def make_predictions(noise: float, seed: int = 0, n_folds: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    test_labels = rng.integers(0, 2, 200)
    rows = []
    for k in range(n_folds):
        val_labels = rng.integers(0, 2, 100)
        for role, labels in (("val", val_labels), ("test", test_labels)):
            ids = [f"{role}{k if role == 'val' else ''}_{i}" for i in range(len(labels))]
            rows.append(pd.DataFrame({
                "fold": f"cv_fold_{k}", "role": role, "record_id": ids, "label": labels,
                "score": labels + noise * rng.normal(size=len(labels)),
            }))
    return pd.concat(rows, ignore_index=True)


def test_thresholds_use_validation_only():
    predictions = make_predictions(noise=0.1)
    shifted = predictions.copy()
    shifted.loc[shifted["role"] == "test", "score"] += 100  # test scores must not move the threshold
    assert fold_thresholds(predictions) == fold_thresholds(shifted)


def test_perfect_scores_give_perfect_results():
    summary = summarize_shared_test(make_predictions(noise=0.01), n_resamples=50)
    assert summary["test_macc_mean"] == 1 and summary["test_macc_ci_low"] == 1
    per_fold = evaluate_folds(make_predictions(noise=0.01))
    assert set(per_fold["role"]) == {"val", "test"} and len(per_fold) == 6


def test_paired_comparison():
    good, bad = make_predictions(noise=0.3, seed=1), make_predictions(noise=3.0, seed=1)
    same = paired_comparison(good, good, n_resamples=50)
    assert same["delta_macc_mean"] == 0 and same["delta_macc_ci_low"] == 0
    worse = paired_comparison(good, bad, n_resamples=200)
    assert worse["delta_macc_ci_high"] < 0 and worse["folds_b_worse"] == 3


def test_save_and_load_round_trip(tmp_path):
    predictions = make_predictions(noise=0.5)
    save_predictions(predictions, "exp", "proto", tmp_path)
    loaded = load_predictions("exp", "proto", tmp_path)
    assert len(loaded) == len(predictions)
    with pytest.raises(ValueError):
        save_predictions(pd.concat([predictions, predictions.iloc[:1]]), "exp", "proto", tmp_path)
