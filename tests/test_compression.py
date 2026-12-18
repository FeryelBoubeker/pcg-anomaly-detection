"""Tests for src.compression (quantisation, pruning, low-rank)."""

import copy

import pytest
import torch
from torch import nn

from src.compression.low_rank import break_even_rank, factorize_conv1x1, factorize_pointwise
from src.compression.pruning import global_magnitude_prune, make_pruning_permanent, prune_channels, sparsity_of
from src.compression.quantization import fake_quantize_weights, fp16_weights, post_training_quantize
from src.models import INPUT_SHAPE, count_parameters, make_model, tensor_payload_bytes


@pytest.fixture(scope="module")
def model():
    """A model with non-trivial BatchNorm statistics and varied outputs."""
    torch.manual_seed(0)
    m = make_model("dscnn")
    m.train()
    for _ in range(3):
        m(torch.randn(32, *INPUT_SHAPE))
    with torch.no_grad():
        for bn in (x for x in m.modules() if isinstance(x, nn.BatchNorm2d)):
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.2, 0.2)
    return m.eval()


@pytest.fixture(scope="module")
def inputs():
    """Inputs whose scale and offset differ per sample: with plain white noise, global
    average pooling makes every output almost identical (std ~1e-4), and a quantisation
    test would only measure rounding noise."""
    torch.manual_seed(1)
    scale = 0.2 + 2 * torch.rand(64, 1, 1, 1)
    offset = torch.randn(64, 1, 1, 1)
    return torch.randn(64, *INPUT_SHAPE) * scale + offset


def test_fake_quantize_weights_limits_distinct_values(model):
    quantized = fake_quantize_weights(model, bits=4)
    weight = quantized.blocks[-1].pointwise[0].weight
    for channel in weight:
        assert torch.unique(channel).numel() <= 15  # levels -7..7
    assert not torch.equal(weight, model.blocks[-1].pointwise[0].weight)


def test_fp16_weights_change_output_very_little(model, inputs):
    torch.testing.assert_close(fp16_weights(model)(inputs), model(inputs), atol=1e-2, rtol=1e-2)


def test_post_training_quantization_is_close_and_smaller(model, inputs):
    quantized = post_training_quantize(model, inputs)
    reference, output = model(inputs), quantized(inputs)
    # An untrained network gives almost constant outputs, so correlation is meaningless here;
    # what matters for a decision is the absolute logit error (0.01 = < 0.25 % in probability).
    assert (output - reference).abs().max() < 0.01
    assert tensor_payload_bytes(quantized) < 0.4 * tensor_payload_bytes(model)  # ~4x smaller weights


def test_quantized_model_save_load_round_trip(model, inputs, tmp_path, monkeypatch):
    """INT8 models must reload with identical outputs (torch.save of quantised modules does not)."""
    from src.compression import experiments

    monkeypatch.setattr(experiments, "MODELS_DIR", tmp_path)
    quantized = post_training_quantize(model, inputs)
    path = experiments.save_model(quantized, "exp", "protocol", "fold")
    assert path.suffix == ".ts" and experiments.is_quantized(quantized)
    torch.testing.assert_close(experiments.load_model("exp", "protocol", "fold")(inputs), quantized(inputs), atol=0, rtol=0)

    path = experiments.save_model(copy.deepcopy(model), "exp", "protocol", "fold")  # float model replaces it
    assert path.suffix == ".pt" and not path.with_suffix(".ts").exists()
    torch.testing.assert_close(experiments.load_model("exp", "protocol", "fold")(inputs), model(inputs))


def test_global_magnitude_pruning_reaches_target_sparsity(model):
    pruned = make_pruning_permanent(global_magnitude_prune(model, 0.7))
    assert sparsity_of(pruned) == pytest.approx(0.7, abs=0.01)
    assert sparsity_of(model) < 0.01  # original untouched


def test_channel_pruning_keep_all_is_identity(model, inputs):
    torch.testing.assert_close(prune_channels(model, 1.0)(inputs), model(inputs))


def test_channel_pruning_halves_channels(model, inputs):
    small = prune_channels(model, 0.5)
    assert small.channels == (8, 12, 16, 24, 32)
    assert count_parameters(small) < 0.35 * count_parameters(model)
    assert torch.isfinite(small(inputs)).all()


def test_full_rank_factorization_is_exact():
    conv = nn.Conv2d(12, 20, 1)
    x = torch.randn(2, 12, 5, 7)
    torch.testing.assert_close(factorize_conv1x1(conv, 12)(x), conv(x), atol=1e-5, rtol=1e-4)


def test_factorize_pointwise_reduces_parameters(model, inputs):
    factorized = factorize_pointwise(model, 0.25)
    assert count_parameters(factorized) < count_parameters(model)
    assert factorized(inputs).shape == model(inputs).shape
    assert break_even_rank(48, 64) == pytest.approx(27.43, abs=0.01)
