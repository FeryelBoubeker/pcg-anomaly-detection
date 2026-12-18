"""Low-rank factorisation of the pointwise (1x1) convolutions.

A 1x1 convolution from ``C_in`` to ``C_out`` channels is a matrix
``W`` (``C_out x C_in``) applied at every position. The truncated singular
value decomposition ``W ~ U_r S_r V_r^T`` (best rank-r approximation,
Eckart-Young theorem) replaces it by two thinner 1x1 convolutions:

    C_in --(sqrt(S_r) V_r^T)--> r --(U_r sqrt(S_r))--> C_out

which costs ``r * (C_in + C_out)`` instead of ``C_in * C_out`` weights and MACs.
It only pays off when ``r < C_in * C_out / (C_in + C_out)``; for the small
matrices of a compact network this break-even rank is low, which is why the
gain is expected to be modest here (see the compression notebook).

The depthwise 3x3 filters (9 weights per channel) are left alone: they are
already tiny and have no useful low-rank structure.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from src.models import PCGNet, SeparableBlock


def factorize_conv1x1(conv: nn.Conv2d, rank: int) -> nn.Sequential:
    """Two 1x1 convolutions whose product is the best rank-``rank`` approximation of ``conv``."""
    if conv.kernel_size != (1, 1) or conv.groups != 1:
        raise ValueError("Only dense 1x1 convolutions can be factorised")
    weight = conv.weight.detach().flatten(1)  # (C_out, C_in)
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    root = s[:rank].sqrt()
    first = nn.Conv2d(conv.in_channels, rank, 1, bias=False)
    second = nn.Conv2d(rank, conv.out_channels, 1, bias=conv.bias is not None)
    first.weight.data.copy_((root[:, None] * vh[:rank]).view(rank, conv.in_channels, 1, 1))
    second.weight.data.copy_((u[:, :rank] * root[None, :]).view(conv.out_channels, rank, 1, 1))
    if conv.bias is not None:
        second.bias.data.copy_(conv.bias.detach())
    return nn.Sequential(first, second)


def break_even_rank(c_in: int, c_out: int) -> float:
    return c_in * c_out / (c_in + c_out)


def factorize_pointwise(model: PCGNet, rank_ratio: float) -> nn.Module:
    """Copy of ``model`` where every pointwise conv is replaced by its rank-r factorisation,
    with ``r = round(rank_ratio * min(C_in, C_out))``, only when that saves weights."""
    model = copy.deepcopy(model).cpu().eval()
    for block in model.blocks:
        if not isinstance(block, SeparableBlock):
            continue
        conv = block.pointwise[0]
        rank = max(1, int(round(rank_ratio * min(conv.in_channels, conv.out_channels))))
        if rank < break_even_rank(conv.in_channels, conv.out_channels):
            block.pointwise[0] = factorize_conv1x1(conv, rank)
    return model


def singular_value_energy(model: PCGNet) -> dict[str, torch.Tensor]:
    """Cumulative fraction of squared singular values of each pointwise weight matrix."""
    energies = {}
    for index, block in enumerate(model.blocks):
        if isinstance(block, SeparableBlock) and isinstance(block.pointwise[0], nn.Conv2d):
            s = torch.linalg.svdvals(block.pointwise[0].weight.detach().flatten(1))
            energies[f"block{index + 1}"] = torch.cumsum(s**2, 0) / torch.sum(s**2)
    return energies
