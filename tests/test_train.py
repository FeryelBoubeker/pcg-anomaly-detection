"""Tests for src.train helpers (aggregation, distillation loss, crops)."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from src.preprocessing import WindowConfig
from src.compression.distillation import distillation_loss
from src.train import RecordingSet, TrainConfig, build_model, recording_scores


def test_recording_scores_average_window_probabilities():
    logits = np.array([0.0, 0.0, 100.0, -100.0, 100.0])
    owner = np.array([0, 0, 1, 1, 2])
    np.testing.assert_allclose(recording_scores(logits, owner, 3), [0.5, 0.5, 1.0])


def test_distillation_loss_limits():
    student, teacher = torch.randn(32), torch.randn(32)
    labels = torch.randint(0, 2, (32,)).float()
    pos_weight = torch.tensor(3.0)
    hard = F.binary_cross_entropy_with_logits(student, labels, pos_weight=pos_weight)
    assert distillation_loss(student, teacher, labels, pos_weight, alpha=0.0, temperature=2.0) == pytest.approx(hard.item())
    # with alpha = 1 the loss is minimal when the student copies the teacher
    copy_loss = distillation_loss(teacher, teacher, labels, pos_weight, alpha=1.0, temperature=2.0)
    other_loss = distillation_loss(-teacher, teacher, labels, pos_weight, alpha=1.0, temperature=2.0)
    assert copy_loss < other_loss


def test_recording_set_crops_and_windows():
    signals = {"r1": np.arange(5000, dtype=np.float32), "r2": np.arange(7000, dtype=np.float32)}
    labels = pd.Series({"r1": 0, "r2": 1})
    recordings = RecordingSet(["r1", "r2"], signals, labels)
    indices, crops = recordings.random_crops(np.random.default_rng(0), 3, 3000)
    assert sorted(indices.tolist()) == [0, 0, 0, 1, 1, 1]
    for i, crop in zip(indices, crops):
        assert len(crop) == 3000 and np.all(np.diff(crop) == 1)  # contiguous piece of its own recording
        assert crop[-1] < len(signals[["r1", "r2"][i]])
    windows, owner = recordings.all_windows(WindowConfig())
    assert owner.tolist() == [0, 0, 1, 1, 1]  # (5000-3000)//1500+1 = 2 and (7000-3000)//1500+1 = 3


def test_initial_weights_depend_only_on_the_seed():
    def weights(previous_seed):
        torch.manual_seed(previous_seed)  # whatever ran earlier in the same process
        return build_model(TrainConfig(seed=3)).state_dict()

    first, second = weights(1), weights(2)
    assert all(torch.equal(first[name], second[name]) for name in first)
