"""Apply every compression technique to the trained fold models and evaluate them.

For each technique and each fold of a protocol, the floating-point model of
``base`` experiment is loaded, compressed (and fine-tuned on the *training*
recordings of the same fold when the technique needs it, with early stopping
on the fold's validation recordings), then scored on validation and test.
The scores are saved like any other experiment, so ``src.benchmark`` applies
the same threshold rule and can make *paired* comparisons with the
uncompressed model. Costs are measured on the fold-0 model.

Example::

    python -m src.compression.experiments --base dscnn --techniques ptq_int8 prune_channels_50
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.benchmark import RESULTS_DIR, save_predictions
from src.compression.low_rank import factorize_pointwise
from src.compression.pruning import (
    global_magnitude_prune,
    make_pruning_permanent,
    prune_channels,
    sparsity_of,
)
from src.compression.quantization import (
    convert_qat,
    fake_quantize_weights,
    fp16_weights,
    post_training_quantize,
    prepare_qat,
    QUANTIZED_ENGINE,
)
from src.dataset import load_metadata
from src.models import (
    INPUT_SHAPE,
    count_parameters,
    measure_latency_ms,
    profile_macs_and_memory,
    serialized_size_bytes,
    tensor_payload_bytes,
)
from src.preprocessing import LogSpectrogram, WindowConfig, load_processed_dataset
from src.splits import PROTOCOLS, SPLITS_DIR, Fold, load_folds
from src.train import MODELS_DIR, RecordingSet, TrainConfig, fit, fold_predictions, load_checkpoint, resolve_device

COSTS_PATH = RESULTS_DIR / "compression_costs.csv"
N_CALIBRATION_WINDOWS = 2048
FINE_TUNE = TrainConfig(epochs=15, learning_rate=1e-3, patience=15)
QAT_FINE_TUNE = TrainConfig(epochs=6, learning_rate=2e-4, patience=6, device="cpu")

# name -> parameters. "kind" selects the transformation; "then_ptq" adds INT8 PTQ at the end.
TECHNIQUES: dict[str, dict] = {
    "finetune": {"kind": "finetune"},  # control: same fine-tuning, no compression
    "fp16": {"kind": "fp16"},
    "int4_weights": {"kind": "int_weights", "bits": 4},
    "ptq_int8": {"kind": "none", "then_ptq": True},
    "qat_int8": {"kind": "qat"},
    "prune_unstructured_50": {"kind": "unstructured", "sparsity": 0.5},
    "prune_unstructured_70": {"kind": "unstructured", "sparsity": 0.7},
    "prune_unstructured_90": {"kind": "unstructured", "sparsity": 0.9},
    "prune_channels_75": {"kind": "channels", "keep_ratio": 0.75},
    "prune_channels_50": {"kind": "channels", "keep_ratio": 0.5},
    "lowrank_50": {"kind": "lowrank", "rank_ratio": 0.5},
    "lowrank_25": {"kind": "lowrank", "rank_ratio": 0.25},
    "prune_channels_50_ptq_int8": {"kind": "channels", "keep_ratio": 0.5, "then_ptq": True},
}

# Storage per weight (bits) used for the theoretical weight-memory column.
BITS_PER_WEIGHT = {"fp16": 16, "int4_weights": 4}


def is_quantized(model: nn.Module) -> bool:
    """True if the model contains real integer (``torch.ao.nn.quantized``) modules."""
    return any(type(m).__module__.startswith("torch.ao.nn.quantized") for m in model.modules())


def model_path(experiment: str, protocol: str, fold: str, quantized: bool) -> Path:
    # INT8 models are saved as TorchScript (.ts): pickling quantised modules with
    # torch.save does not round-trip, and TorchScript is the deployable format anyway.
    return MODELS_DIR / experiment / protocol / f"{fold}.{'ts' if quantized else 'pt'}"


def save_model(model: nn.Module, experiment: str, protocol: str, fold: str) -> Path:
    quantized = is_quantized(model)
    path = model_path(experiment, protocol, fold, quantized)
    path.parent.mkdir(parents=True, exist_ok=True)
    if quantized:
        torch.jit.save(torch.jit.script(model), path)
    else:
        torch.save(model, path)
    stale = model_path(experiment, protocol, fold, not quantized)
    stale.unlink(missing_ok=True)  # a file of the other format left by an older run
    return path


def load_model(experiment: str, protocol: str, fold: str) -> nn.Module:
    """Load the model of any experiment: TorchScript (INT8), full module, or training checkpoint."""
    torch.backends.quantized.engine = QUANTIZED_ENGINE
    if model_path(experiment, protocol, fold, quantized=True).is_file():
        return torch.jit.load(model_path(experiment, protocol, fold, quantized=True)).eval()
    loaded = torch.load(model_path(experiment, protocol, fold, quantized=False), weights_only=False)
    if isinstance(loaded, dict):  # training checkpoint (state dict + architecture) from src.train
        return load_checkpoint(experiment, protocol, fold)
    return loaded.eval()


def calibration_inputs(train: RecordingSet, seed: int, window: WindowConfig = WindowConfig()) -> torch.Tensor:
    """Spectrograms of random crops of *training* recordings (for INT8 calibration)."""
    rng = np.random.default_rng(seed)
    crops_per_recording = int(np.ceil(N_CALIBRATION_WINDOWS / len(train)))
    _, crops = train.random_crops(rng, crops_per_recording, window.window_samples)
    with torch.no_grad():
        return LogSpectrogram(window)(torch.from_numpy(np.stack(crops[:N_CALIBRATION_WINDOWS])))


def compress(base: nn.Module, technique: str, train: RecordingSet, val: RecordingSet, seed: int) -> tuple[nn.Module, str]:
    """Apply ``technique``; return the compressed model and the device to run it on."""
    spec = TECHNIQUES[technique]
    kind = spec["kind"]
    fine_tune = replace(FINE_TUNE, seed=seed)
    if kind == "none":
        model = base
    elif kind == "finetune":
        model, _ = fit(base, train, val, fine_tune)
    elif kind == "fp16":
        model = fp16_weights(base)
    elif kind == "int_weights":
        model = fake_quantize_weights(base, spec["bits"])
    elif kind == "qat":
        model, _ = fit(prepare_qat(base), train, val, replace(QAT_FINE_TUNE, seed=seed))
        return convert_qat(model), "cpu"
    elif kind == "unstructured":
        model, _ = fit(global_magnitude_prune(base, spec["sparsity"]), train, val, fine_tune)
        model = make_pruning_permanent(model)
    elif kind == "channels":
        model, _ = fit(prune_channels(base, spec["keep_ratio"]), train, val, fine_tune)
    elif kind == "lowrank":
        model, _ = fit(factorize_pointwise(base, spec["rank_ratio"]), train, val, fine_tune)
    else:
        raise ValueError(f"Unknown technique kind {kind!r}")
    if spec.get("then_ptq"):
        return post_training_quantize(model.cpu(), calibration_inputs(train, seed)), "cpu"
    return model.cpu().eval(), str(resolve_device())


def measure_costs(experiment: str, technique: str, model: nn.Module, float_model: nn.Module) -> dict:
    """Costs of one compressed model. MACs and parameter counts are measured on the
    floating-point network with the same architecture (quantisation does not change them)."""
    spec = TECHNIQUES[technique]
    quantized = spec.get("then_ptq") or spec["kind"] == "qat"
    bits = 8 if quantized else BITS_PER_WEIGHT.get(technique, 32)
    stats = profile_macs_and_memory(float_model)
    parameters = count_parameters(float_model)
    nonzero = count_parameters(float_model, nonzero_only=True)
    return {
        "experiment": experiment,
        "technique": technique,
        "parameters": parameters,
        "nonzero_parameters": nonzero,
        "weight_sparsity": sparsity_of(float_model),
        "bits_per_weight": bits,
        "weights_kB": parameters * bits / 8 / 1024,
        "macs": stats["macs"],
        "peak_activation_kB": stats["peak_activation_values"] * (1 if quantized else 4) / 1024,
        "payload_kB": tensor_payload_bytes(model) / 1024,
        "file_kB": serialized_size_bytes(model) / 1024,
        "latency_ms": measure_latency_ms(model),
    }


def run_fold(base_experiment: str, technique: str, fold: Fold, seed: int, measure: bool) -> tuple[pd.DataFrame, dict | None]:
    torch.set_num_threads(2)
    signals = load_processed_dataset()
    labels = load_metadata().set_index("record_id")["label"]
    train = RecordingSet(fold.train_ids, signals, labels)
    val = RecordingSet(fold.val_ids, signals, labels)
    base = load_checkpoint(base_experiment, fold.protocol, fold.name)
    model, device = compress(base, technique, train, val, seed)
    experiment = f"{base_experiment}_{technique}"
    save_model(model, experiment, fold.protocol, fold.name)
    predictions = fold_predictions(model, fold, signals, labels, device)
    costs = None
    if measure:
        float_model = model
        if TECHNIQUES[technique].get("then_ptq") or TECHNIQUES[technique]["kind"] == "qat":
            # same architecture in floating point, for MAC / parameter counting
            float_model = prune_channels(base, TECHNIQUES[technique]["keep_ratio"]) if "keep_ratio" in TECHNIQUES[technique] else base
        costs = measure_costs(experiment, technique, model.cpu(), float_model.cpu().eval())
    return predictions, costs


def run_technique(base_experiment: str, technique: str, protocol: str, jobs: int) -> None:
    folds = load_folds(SPLITS_DIR / f"{protocol}.csv")
    args = [(base_experiment, technique, fold, 1000 + i, i == 0) for i, fold in enumerate(folds)]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run_fold, *zip(*args)))
    experiment = f"{base_experiment}_{technique}"
    save_predictions(pd.concat([p for p, _ in results], ignore_index=True), experiment, protocol)
    costs = results[0][1]
    if costs is not None and protocol == PROTOCOLS[0]:
        table = pd.read_csv(COSTS_PATH) if COSTS_PATH.is_file() else pd.DataFrame()
        if not table.empty:
            table = table[table["experiment"] != experiment]
        pd.concat([table, pd.DataFrame([costs])], ignore_index=True).to_csv(COSTS_PATH, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compress the fold models of a trained experiment.")
    parser.add_argument("--base", default="dscnn", help="trained experiment to compress")
    parser.add_argument("--techniques", nargs="+", default=list(TECHNIQUES), choices=list(TECHNIQUES))
    parser.add_argument("--protocol", choices=PROTOCOLS, default=PROTOCOLS[0])
    parser.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1))
    args = parser.parse_args()
    for technique in args.techniques:
        run_technique(args.base, technique, args.protocol, args.jobs)
        print(f"done {args.base}_{technique} ({args.protocol})", flush=True)


if __name__ == "__main__":
    main()
