"""Tests for src.models (architecture, fusion, cost measurement)."""

import copy

import pytest
import torch
from torch import nn

from src.models import (
    INPUT_SHAPE,
    MODEL_CONFIGS,
    PCGNet,
    count_parameters,
    make_model,
    profile_macs_and_memory,
)


@pytest.mark.parametrize("name", sorted(MODEL_CONFIGS))
def test_output_is_one_logit_per_window(name):
    model = make_model(name).eval()
    assert model(torch.randn(3, *INPUT_SHAPE)).shape == (3,)


def test_mac_count_matches_hand_calculation():
    model = PCGNet(channels=(4, 8), strides=(2, 1), separable=True)
    # stem: 1->4, 3x3, stride 2 on 48x144 -> 24x72 ; block: dw 4ch 3x3 + pw 4->8 on 24x72 ; linear 8->1
    positions = 24 * 72
    expected = positions * 4 * 9 + positions * 4 * 9 + positions * 4 * 8 + 8
    assert profile_macs_and_memory(model)["macs"] == expected


def test_separable_model_is_much_cheaper_than_standard():
    ds, standard = make_model("dscnn"), make_model("cnn_standard")
    assert count_parameters(ds) * 5 < count_parameters(standard)
    assert profile_macs_and_memory(ds)["macs"] * 5 < profile_macs_and_memory(standard)["macs"]


def test_fusion_preserves_the_output():
    model = make_model("dscnn")
    model.train()
    model(torch.randn(16, *INPUT_SHAPE))  # give BatchNorm non-trivial running statistics
    model.eval()
    fused = copy.deepcopy(model)
    fused.fuse_model()
    x = torch.randn(4, *INPUT_SHAPE)
    torch.testing.assert_close(fused(x), model(x), atol=1e-4, rtol=1e-4)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in fused.modules())
