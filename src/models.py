"""Lightweight CNN for PCG log-spectrograms, and tools to measure its cost.

Architecture (``PCGNet``), designed to be small *from the start* (Axis 1):

    input (1 x 48 freq x 144 frames, one 3 s window)
    stem      : 3x3 conv, stride 2            (standard convolution)
    4 blocks  : depthwise 3x3 conv -> pointwise 1x1 conv   (MobileNet-v1 style)
    head      : global average pooling -> dropout -> linear -> 1 logit

Why depthwise-separable convolutions? A standard k x k convolution from C_in
to C_out channels costs ``k^2 * C_in * C_out`` multiply-accumulates (MACs)
per output position. Splitting it into a depthwise k x k convolution (one
filter per channel, ``k^2 * C_in``) and a pointwise 1x1 convolution
(``C_in * C_out``) divides the cost by about ``1 / C_out + 1 / k^2``, i.e.
8-9x for 3x3 kernels. ``separable=False`` builds the same network with
standard convolutions, for the ablation.

Every Conv -> BatchNorm -> ReLU triple is an ``nn.Sequential`` named
``0, 1, 2`` so that it can be fused for INT8 quantisation, and the network
has ``QuantStub``/``DeQuantStub`` (identity in floating point).
"""

from __future__ import annotations

import io
import time
from collections.abc import Sequence

import torch
from torch import nn
from torch.ao.quantization import DeQuantStub, QuantStub, fuse_modules

INPUT_SHAPE = (1, 48, 144)  # (channels, frequency bins, frames) of one 3 s window


class ConvBNReLU(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, kernel_size: int, stride: int = 1, groups: int = 1) -> None:
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel_size, stride, padding=kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=False),
        )


class SeparableBlock(nn.Module):
    """Depthwise 3x3 (spatial filtering per channel) + pointwise 1x1 (channel mixing)."""

    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.depthwise = ConvBNReLU(c_in, c_in, 3, stride, groups=c_in)
        self.pointwise = ConvBNReLU(c_in, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class StandardBlock(nn.Module):
    """Plain 3x3 convolution with the same input/output shapes as ``SeparableBlock``."""

    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.conv = ConvBNReLU(c_in, c_out, 3, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class PCGNet(nn.Module):
    """Small CNN mapping one log-spectrogram window to one logit (abnormal vs normal)."""

    def __init__(
        self,
        channels: Sequence[int] = (16, 24, 32, 48, 64),
        strides: Sequence[int] = (2, 1, 2, 2, 2),
        separable: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if len(channels) != len(strides):
            raise ValueError("channels and strides must have the same length")
        self.channels = tuple(int(c) for c in channels)
        self.strides = tuple(strides)
        self.separable = separable
        block = SeparableBlock if separable else StandardBlock
        self.quant = QuantStub()
        self.stem = ConvBNReLU(1, self.channels[0], 3, strides[0])
        self.blocks = nn.Sequential(
            *[block(c_in, c_out, s) for c_in, c_out, s in zip(self.channels[:-1], self.channels[1:], strides[1:])]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.channels[-1], 1)
        self.dequant = DeQuantStub()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.blocks(self.stem(x))
        x = torch.flatten(self.pool(x), 1)
        x = self.classifier(self.dropout(x))
        return self.dequant(x).squeeze(1)

    def fuse_model(self) -> None:
        """Fuse every Conv-BN-ReLU in place (BN folded into the conv weights). Eval mode only."""
        for module in self.modules():
            if isinstance(module, ConvBNReLU):
                fuse_modules(module, ["0", "1", "2"], inplace=True)

    def fuse_model_qat(self) -> None:
        """Same as ``fuse_model`` but keeps BN trainable (for quantisation-aware training)."""
        from torch.ao.quantization import fuse_modules_qat

        for module in self.modules():
            if isinstance(module, ConvBNReLU):
                fuse_modules_qat(module, ["0", "1", "2"], inplace=True)


# Named configurations used in the experiments.
MODEL_CONFIGS: dict[str, dict] = {
    "dscnn": {"channels": (16, 24, 32, 48, 64), "separable": True},  # main lightweight model
    "cnn_standard": {"channels": (16, 24, 32, 48, 64), "separable": False},  # ablation: no separable conv
    "dscnn_x2": {"channels": (32, 48, 64, 96, 128), "separable": True},  # wider: teacher for distillation
    "dscnn_x0.5": {"channels": (8, 12, 16, 24, 32), "separable": True},  # narrower: student
}


def make_model(name: str, **overrides) -> PCGNet:
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model {name!r}, expected one of {sorted(MODEL_CONFIGS)}")
    return PCGNet(**{**MODEL_CONFIGS[name], **overrides})


# --------------------------------------------------------------------------- #
# Cost measurement
# --------------------------------------------------------------------------- #


def count_parameters(model: nn.Module, nonzero_only: bool = False) -> int:
    """Learned weights and biases of convolution, BatchNorm and linear layers.

    ``nonzero_only`` counts only non-zero values (for pruned models; uses the
    *effective* weight, i.e. after the pruning mask). Works on floating-point
    models; a quantised model has the same count as the model it came from.
    """
    total = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            for name in ("weight", "bias"):
                tensor = getattr(module, name, None)
                if tensor is not None:
                    total += int(torch.count_nonzero(tensor)) if nonzero_only else tensor.numel()
    return total


def trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def profile_macs_and_memory(model: nn.Module, input_shape: Sequence[int] = INPUT_SHAPE) -> dict[str, int]:
    """Multiply-accumulates of one forward pass, and peak activation size.

    MACs are counted for convolutions and linear layers (BatchNorm and ReLU are
    folded into the convolution at deployment time and are negligible). The
    peak activation is the largest ``input + output`` of any layer, in number
    of values: with layers executed one after the other, this is the
    activation memory a microcontroller runtime needs (times bytes per value).
    """
    stats = {"macs": 0, "peak_activation_values": 0}

    def hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        x = inputs[0]
        if isinstance(module, nn.Conv2d):
            kernel = module.kernel_size[0] * module.kernel_size[1]
            stats["macs"] += output.numel() * kernel * module.in_channels // module.groups
        elif isinstance(module, nn.Linear):
            stats["macs"] += module.in_features * module.out_features
        stats["peak_activation_values"] = max(stats["peak_activation_values"], x.numel() + output.numel())

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    model.train(was_training)
    for handle in handles:
        handle.remove()
    return stats


def serialized_size_bytes(model: nn.Module) -> int:
    """Size of the saved ``state_dict`` (what would be stored in flash, plus small metadata)."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def tensor_payload_bytes(model: nn.Module) -> int:
    """Bytes of the tensors themselves (weights, biases, quantisation scales), without the
    file-format overhead. For a model of a few thousand weights, ``torch.save`` metadata
    (tensor names, pickling) is larger than the weights, so this is the fair size measure."""

    def size(value) -> int:
        if isinstance(value, (tuple, list)):
            return sum(size(v) for v in value)
        if torch.is_tensor(value):
            if value.is_quantized:
                scales = value.q_per_channel_scales().numel() * 8 if value.qscheme() in (
                    torch.per_channel_affine, torch.per_channel_symmetric) else 8
                return value.numel() * value.element_size() + scales
            return value.numel() * value.element_size()
        return 0

    return sum(
        size(v) for k, v in model.state_dict().items() if not k.endswith("num_batches_tracked")
    )


def measure_latency_ms(
    model: nn.Module, input_shape: Sequence[int] = INPUT_SHAPE, n_runs: int = 200, n_threads: int = 1
) -> float:
    """Median latency of one window (batch size 1) on this computer's CPU, single thread.

    This is a *relative* measure to compare models on the same machine; it is
    not the latency of a microcontroller.
    """
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(n_threads)
    model.eval()
    x = torch.randn(1, *input_shape)
    timings = []
    with torch.no_grad():
        for _ in range(20):
            model(x)
        for _ in range(n_runs):
            start = time.perf_counter()
            model(x)
            timings.append(time.perf_counter() - start)
    torch.set_num_threads(previous_threads)
    timings.sort()
    return 1000 * timings[len(timings) // 2]


def profile_model(model: nn.Module, input_shape: Sequence[int] = INPUT_SHAPE, bytes_per_value: int = 4) -> dict:
    """All cost metrics of one model in a flat dictionary."""
    stats = profile_macs_and_memory(model, input_shape)
    parameters = count_parameters(model)
    return {
        "parameters": parameters,
        "weights_kB": parameters * bytes_per_value / 1024,  # raw weight storage, no file overhead
        "nonzero_parameters": count_parameters(model, nonzero_only=True),
        "macs": stats["macs"],
        "peak_activation_kB": stats["peak_activation_values"] * bytes_per_value / 1024,
        "payload_kB": tensor_payload_bytes(model) / 1024,
        "file_kB": serialized_size_bytes(model) / 1024,
        "latency_ms": measure_latency_ms(model, input_shape),
    }
