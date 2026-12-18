"""Pruning: remove the least important weights, then fine-tune.

Two families, with very different practical consequences:

* **Unstructured magnitude pruning** (``global_magnitude_prune``): set the
  ``sparsity`` fraction of weights with the smallest absolute value to zero,
  ranked globally over all layers (Han et al., 2015). The tensors keep their
  shape, so a dense runtime is *not* faster and the file is not smaller unless
  a sparse storage format is used. Implemented with ``torch.nn.utils.prune``
  (the mask is re-applied in every forward pass during fine-tuning).

* **Structured channel pruning** (``prune_channels``): remove whole channels,
  ranked by the L1 norm of their filter scaled by the BatchNorm factor
  ``|gamma| / sqrt(var + eps)`` (Li et al., 2017; Liu et al., 2017). The result is
  a genuinely smaller dense ``PCGNet``: fewer parameters, MACs, activations and
  lower latency on any hardware.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn.utils import prune

from src.models import ConvBNReLU, PCGNet, SeparableBlock


# --------------------------------------------------------------------------- #
# Unstructured
# --------------------------------------------------------------------------- #


def _prunable(model: nn.Module) -> list[tuple[nn.Module, str]]:
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def global_magnitude_prune(model: nn.Module, sparsity: float) -> nn.Module:
    """Copy of ``model`` with masks zeroing ``sparsity`` of the conv/linear weights (global L1 ranking)."""
    if not 0 <= sparsity < 1:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    model = copy.deepcopy(model)
    prune.global_unstructured(_prunable(model), pruning_method=prune.L1Unstructured, amount=sparsity)
    return model


def make_pruning_permanent(model: nn.Module) -> nn.Module:
    """Fold the masks into the weights (``weight = weight_orig * mask``) and drop them."""
    for module, name in _prunable(model):
        if prune.is_pruned(module) and hasattr(module, f"{name}_mask"):
            prune.remove(module, name)
    return model


def sparsity_of(model: nn.Module) -> float:
    """Fraction of zero weights in conv/linear layers."""
    weights = [m.weight for m, _ in _prunable(model)]
    total = sum(w.numel() for w in weights)
    return sum(int((w == 0).sum()) for w in weights) / total


# --------------------------------------------------------------------------- #
# Structured
# --------------------------------------------------------------------------- #


def _channel_importance(layer: ConvBNReLU) -> torch.Tensor:
    conv, bn = layer[0], layer[1]
    bn_scale = bn.weight.abs() / torch.sqrt(bn.running_var + bn.eps)
    return conv.weight.detach().abs().flatten(1).sum(dim=1) * bn_scale.detach()


def _copy_conv_bn(source: ConvBNReLU, target: ConvBNReLU, out_idx: torch.Tensor, in_idx: torch.Tensor | None) -> None:
    weight = source[0].weight.detach()[out_idx]
    if in_idx is not None:
        weight = weight[:, in_idx]
    target[0].weight.data.copy_(weight)
    for name in ("weight", "bias", "running_mean", "running_var"):
        getattr(target[1], name).data.copy_(getattr(source[1], name).detach()[out_idx])


def prune_channels(model: PCGNet, keep_ratio: float) -> PCGNet:
    """Return a new, smaller separable ``PCGNet`` keeping ``keep_ratio`` of every layer's channels.

    Channel ``c`` produced by the stem or by a pointwise conv is consumed by the
    next depthwise conv (same channel) and the next pointwise conv (input
    channel ``c``), or by the classifier for the last layer; all of them are
    sliced consistently.
    """
    if not model.separable:
        raise ValueError("Channel pruning is implemented for the depthwise-separable PCGNet")
    if not 0 < keep_ratio <= 1:
        raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
    model = model.cpu().eval()
    producers: list[ConvBNReLU] = [model.stem] + [block.pointwise for block in model.blocks]
    kept = []
    for layer in producers:
        importance = _channel_importance(layer)
        n_keep = max(1, int(round(keep_ratio * len(importance))))
        kept.append(torch.sort(torch.topk(importance, n_keep).indices).values)

    small = PCGNet(
        channels=[len(k) for k in kept],
        strides=model.strides,
        separable=True,
        dropout=model.dropout.p,
    ).eval()
    _copy_conv_bn(model.stem, small.stem, kept[0], None)
    for i, (block, small_block) in enumerate(zip(model.blocks, small.blocks)):
        assert isinstance(block, SeparableBlock)
        _copy_conv_bn(block.depthwise, small_block.depthwise, kept[i], None)  # one filter per kept channel
        _copy_conv_bn(block.pointwise, small_block.pointwise, kept[i + 1], kept[i])
    small.classifier.weight.data.copy_(model.classifier.weight.detach()[:, kept[-1]])
    small.classifier.bias.data.copy_(model.classifier.bias.detach())
    return small
