"""Quantisation: store (and compute with) fewer bits per weight/activation.

Intuition: a float32 weight uses 32 bits, but the network rarely needs that
precision. Uniform affine quantisation maps a real value ``x`` to an integer

    q = clamp(round(x / scale) + zero_point, q_min, q_max),   x ~ scale * (q - zero_point)

so INT8 storage is 4x smaller than FP32, and integer arithmetic is much
cheaper on microcontrollers (CMSIS-NN, TFLite-Micro run INT8 kernels).

Implemented variants:

* ``fp16_weights``         weights rounded to float16 (2x smaller), simulated
                            in float32 arithmetic;
* ``fake_quantize_weights`` weight-only symmetric per-output-channel INT-b
                            quantisation (simulates INT4 / INT8 storage);
* ``post_training_quantize`` real INT8 PyTorch model (``QUANTIZED_ENGINE``):
                            Conv-BN-ReLU fusion, observers calibrated on
                            *training* windows, per-channel weights, per-tensor
                            activations;
* ``prepare_qat`` / ``convert_qat`` quantisation-aware training: fake-quant
                            nodes are inserted during fine-tuning so the
                            weights adapt to the rounding.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torch.ao import quantization as tq

from src.models import PCGNet

# "qnnpack" is the ARM engine (Apple silicon, Raspberry Pi) used for the paper. x86 builds of
# PyTorch do not all ship it, so fall back to one of their engines.
QUANTIZED_ENGINE = next(
    (e for e in ("qnnpack", "x86", "fbgemm", "onednn") if e in torch.backends.quantized.supported_engines),
    "qnnpack",
)


def _int8_qconfig() -> tq.QConfig:
    """Per-channel symmetric INT8 weights (each filter has its own scale, important for
    depthwise filters whose ranges differ a lot) and histogram-calibrated activations."""
    return tq.QConfig(
        activation=tq.HistogramObserver.with_args(reduce_range=False),
        weight=tq.PerChannelMinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric),
    )


def _quantizable_weights(model: nn.Module):
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            yield module


def fp16_weights(model: nn.Module) -> nn.Module:
    """Copy of ``model`` whose weights are rounded to float16 (computation stays float32)."""
    model = copy.deepcopy(model).eval()
    with torch.no_grad():
        for tensor in model.state_dict().values():
            if tensor.is_floating_point():
                tensor.copy_(tensor.half().float())
    return model


def fake_quantize_weights(model: nn.Module, bits: int) -> nn.Module:
    """Copy of ``model`` with conv/linear weights quantised to ``bits`` bits (symmetric,
    one scale per output channel) and de-quantised back to float. Activations stay float."""
    if not 2 <= bits <= 16:
        raise ValueError(f"bits must be in [2, 16], got {bits}")
    model = copy.deepcopy(model).eval()
    q_max = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for module in _quantizable_weights(model):
            weight = module.weight
            flat = weight.reshape(weight.shape[0], -1)
            scale = flat.abs().amax(dim=1).clamp(min=1e-12) / q_max
            shape = (-1,) + (1,) * (weight.dim() - 1)
            weight.copy_(torch.clamp(torch.round(weight / scale.view(shape)), -q_max, q_max) * scale.view(shape))
    return model


def post_training_quantize(model: PCGNet, calibration_inputs: torch.Tensor, batch_size: int = 256) -> nn.Module:
    """Static INT8 post-training quantisation.

    Args:
        model: trained floating-point model (not modified).
        calibration_inputs: spectrogram windows from the *training* recordings,
            used only to observe activation ranges (no labels, no test data).
    """
    torch.backends.quantized.engine = QUANTIZED_ENGINE
    quantized = copy.deepcopy(model).cpu().eval()
    quantized.fuse_model()
    quantized.qconfig = _int8_qconfig()
    tq.prepare(quantized, inplace=True)
    with torch.no_grad():
        for start in range(0, len(calibration_inputs), batch_size):
            quantized(calibration_inputs[start : start + batch_size])
    tq.convert(quantized, inplace=True)
    return quantized


def prepare_qat(model: PCGNet) -> nn.Module:
    """Copy of ``model`` with fake-quantisation inserted, ready for fine-tuning (CPU only)."""
    torch.backends.quantized.engine = QUANTIZED_ENGINE
    qat_model = copy.deepcopy(model).cpu().train()
    qat_model.fuse_model_qat()
    qat_model.qconfig = tq.QConfig(
        activation=tq.FakeQuantize.with_args(
            observer=tq.MovingAverageMinMaxObserver, quant_min=0, quant_max=255, dtype=torch.quint8, reduce_range=False
        ),
        weight=tq.FakeQuantize.with_args(
            observer=tq.MovingAveragePerChannelMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
            qscheme=torch.per_channel_symmetric,
        ),
    )
    tq.prepare_qat(qat_model, inplace=True)
    return qat_model


def convert_qat(qat_model: nn.Module) -> nn.Module:
    """Turn a fine-tuned QAT model into a real INT8 model."""
    torch.backends.quantized.engine = QUANTIZED_ENGINE
    return tq.convert(copy.deepcopy(qat_model).cpu().eval(), inplace=False)
