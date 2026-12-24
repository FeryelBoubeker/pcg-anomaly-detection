"""Training and inference for the CNN models.

Training samples are random 3 s crops: at every epoch each training recording
contributes ``crops_per_recording`` crops at random positions. Every recording
therefore weighs the same whatever its length (database e would otherwise
dominate), and the model sees new crops at each epoch (data augmentation).

Inference cuts a recording into 3 s windows with a 1.5 s hop and averages
the window probabilities into one recording score.

Model selection uses only validation data: the checkpoint kept is the epoch
with the best validation ROC-AUC (threshold-free), and the decision threshold
is chosen later on the same validation scores (``src.benchmark``).

Run, for example::

    python -m src.train --experiment dscnn --model dscnn --protocol stratified_holdout_cv
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.benchmark import RESULTS_DIR, save_predictions
from src.compression.distillation import distillation_loss
from src.dataset import PROJECT_ROOT, load_metadata
from src.evaluate import roc_auc
from src.preprocessing import LogSpectrogram, WindowConfig, frame_windows, load_processed_dataset
from src.splits import PROTOCOLS, SPLITS_DIR, Fold, load_folds
from src.models import make_model

MODELS_DIR = PROJECT_ROOT / "models"
HISTORIES_DIR = RESULTS_DIR / "histories"


@dataclass(frozen=True)
class TrainConfig:
    model: str = "dscnn"
    epochs: int = 60
    batch_size: int = 64
    crops_per_recording: int = 4
    learning_rate: float = 3e-3
    weight_decay: float = 1e-3
    patience: int = 15  # stop if the validation AUC has not improved for this many epochs
    seed: int = 0
    num_threads: int = 2
    device: str = "auto"  # "auto" = Apple GPU (mps) or CUDA when available, else CPU
    normalization: str = "window"  # spectrogram normalisation, see WindowConfig
    # knowledge distillation (used only when a teacher is given)
    distillation_alpha: float = 0.5
    distillation_temperature: float = 2.0
    model_overrides: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


class RecordingSet:
    """Preprocessed signals and labels of a list of recordings, held in memory."""

    def __init__(self, record_ids: Sequence[str], signals: dict[str, np.ndarray], labels: pd.Series) -> None:
        self.record_ids = list(record_ids)
        self.signals = [np.asarray(signals[r], dtype=np.float32) for r in self.record_ids]
        self.labels = labels.loc[self.record_ids].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.record_ids)

    def random_crops(self, rng: np.random.Generator, crops_per_recording: int, window_samples: int):
        """Yield ``(waveforms, labels, recording_indices)`` for one epoch of random crops, shuffled."""
        indices = np.repeat(np.arange(len(self)), crops_per_recording)
        rng.shuffle(indices)
        return indices, [
            self.signals[i][start : start + window_samples]
            for i, start in ((i, rng.integers(0, len(self.signals[i]) - window_samples + 1)) for i in indices)
        ]

    def all_windows(self, window: WindowConfig) -> tuple[np.ndarray, np.ndarray]:
        """Every evaluation window and the index of the recording it comes from."""
        windows = [frame_windows(s, window.window_samples, window.hop_samples) for s in self.signals]
        owner = np.concatenate([np.full(len(w), i) for i, w in enumerate(windows)])
        return np.concatenate(windows), owner


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #


def resolve_device(device: str = "auto") -> torch.device:
    """Training runs on the GPU when there is one; results do not depend on it
    beyond floating-point rounding. Quantised models always run on the CPU."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def window_logits(
    model: nn.Module,
    frontend: LogSpectrogram,
    windows: np.ndarray,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    model.eval()
    frontend = frontend.to(device)
    outputs = [
        model(frontend(torch.from_numpy(windows[i : i + batch_size]).to(device))).float().cpu().numpy()
        for i in range(0, len(windows), batch_size)
    ]
    return np.concatenate(outputs)


def recording_scores(logits: np.ndarray, owner: np.ndarray, n_recordings: int) -> np.ndarray:
    """Mean window probability of each recording."""
    probabilities = 1 / (1 + np.exp(-logits.astype(np.float64)))
    return np.bincount(owner, probabilities, n_recordings) / np.bincount(owner, minlength=n_recordings)


def predict(
    model: nn.Module,
    recordings: RecordingSet,
    window: WindowConfig = WindowConfig(),
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """One score (probability of abnormal) per recording. ``model`` must already be on ``device``."""
    windows, owner = recordings.all_windows(window)
    logits = window_logits(model, LogSpectrogram(window), windows, device=device)
    return recording_scores(logits, owner, len(recordings))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def fit(
    model: nn.Module,
    train: RecordingSet,
    val: RecordingSet,
    config: TrainConfig,
    teacher: nn.Module | None = None,
    window: WindowConfig = WindowConfig(),
    after_step: Callable[[nn.Module], None] | None = None,
) -> tuple[nn.Module, pd.DataFrame]:
    """Train ``model`` and return it at its best validation-AUC epoch, with the history.

    ``after_step`` is called after every optimiser step (used e.g. to keep
    pruned weights at zero).
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = resolve_device(config.device)
    model.to(device)
    frontend = LogSpectrogram(window).to(device)
    n_abnormal = train.labels.sum()
    pos_weight = torch.tensor((len(train) - n_abnormal) / n_abnormal, device=device)  # balances the two classes
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train) * config.crops_per_recording / config.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, total_steps=config.epochs * steps_per_epoch, pct_start=0.15
    )
    val_windows, val_owner = val.all_windows(window)
    if teacher is not None:
        teacher.to(device).eval()

    best_auc, best_state, best_epoch, history = -math.inf, None, -1, []
    for epoch in range(config.epochs):
        model.train()
        indices, crops = train.random_crops(rng, config.crops_per_recording, window.window_samples)
        total_loss = 0.0
        for start in range(0, len(indices), config.batch_size):
            batch = torch.from_numpy(np.stack(crops[start : start + config.batch_size])).to(device)
            labels = torch.from_numpy(train.labels[indices[start : start + config.batch_size]]).to(device)
            inputs = frontend(batch)
            logits = model(inputs)
            if teacher is None:
                loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            else:
                with torch.no_grad():
                    teacher_logits = teacher(inputs)
                loss = distillation_loss(
                    logits, teacher_logits, labels, pos_weight,
                    config.distillation_alpha, config.distillation_temperature,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if after_step is not None:
                after_step(model)
            total_loss += loss.item() * len(labels)

        scores = recording_scores(window_logits(model, frontend, val_windows, device=device), val_owner, len(val))
        val_auc = roc_auc(val.labels.astype(int), scores)
        history.append({"epoch": epoch, "train_loss": total_loss / len(indices), "val_auc": val_auc})
        if val_auc > best_auc:
            best_auc, best_epoch, best_state = val_auc, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            break

    model.load_state_dict(best_state)
    if teacher is not None:
        teacher.cpu()
    return model.cpu().eval(), pd.DataFrame(history)


# --------------------------------------------------------------------------- #
# Experiments: one model per fold, predictions saved for src.benchmark
# --------------------------------------------------------------------------- #


def checkpoint_path(experiment: str, protocol: str, fold: str) -> Path:
    return MODELS_DIR / experiment / protocol / f"{fold}.pt"


def fold_predictions(
    model: nn.Module,
    fold: Fold,
    signals: dict,
    labels: pd.Series,
    device: torch.device | str = "cpu",
    window: WindowConfig = WindowConfig(),
) -> pd.DataFrame:
    """Validation and test scores of one fold model (``model`` is moved to ``device``)."""
    model.to(device)
    tables = []
    for role in ("val", "test"):
        recordings = RecordingSet(fold.ids(role), signals, labels)
        tables.append(
            pd.DataFrame(
                {
                    "fold": fold.name,
                    "role": role,
                    "record_id": recordings.record_ids,
                    "label": recordings.labels.astype(int),
                    "score": predict(model, recordings, window, device=device),
                }
            )
        )
    model.cpu()
    return pd.concat(tables, ignore_index=True)


def build_model(config: TrainConfig) -> nn.Module:
    """A new model whose initial weights depend only on ``config`` (seeded *before* construction)."""
    torch.manual_seed(config.seed)
    return make_model(config.model, **config.model_overrides)


def train_fold(experiment: str, fold: Fold, config: TrainConfig, teacher_experiment: str | None = None) -> pd.DataFrame:
    """Train one fold, save checkpoint and history, return the fold's predictions."""
    torch.set_num_threads(config.num_threads)
    signals = load_processed_dataset()
    labels = load_metadata().set_index("record_id")["label"]
    train = RecordingSet(fold.train_ids, signals, labels)
    val = RecordingSet(fold.val_ids, signals, labels)
    teacher = None
    if teacher_experiment is not None:
        teacher = load_checkpoint(teacher_experiment, fold.protocol, fold.name)
    window = WindowConfig(normalization=config.normalization)
    model = build_model(config)
    model, history = fit(model, train, val, config, teacher=teacher, window=window)

    path = checkpoint_path(experiment, fold.protocol, fold.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(config), "state_dict": model.state_dict()}, path)
    HISTORIES_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(HISTORIES_DIR / f"{experiment}__{fold.protocol}__{fold.name}.csv", index=False)
    return fold_predictions(model, fold, signals, labels, resolve_device(config.device), window)


def load_checkpoint(experiment: str, protocol: str, fold: str) -> nn.Module:
    checkpoint = torch.load(checkpoint_path(experiment, protocol, fold), weights_only=False)
    config = checkpoint["config"]
    model = make_model(config["model"], **config.get("model_overrides", {}))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def run_experiment(
    experiment: str,
    protocol: str,
    config: TrainConfig,
    jobs: int = 5,
    teacher_experiment: str | None = None,
) -> pd.DataFrame:
    """Train every fold of ``protocol`` (in parallel processes) and save the predictions."""
    folds = load_folds(SPLITS_DIR / f"{protocol}.csv")
    # A different, fixed seed per fold: runs are reproducible and folds are independent.
    configs = [replace(config, seed=config.seed + index) for index in range(len(folds))]
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(train_fold, [experiment] * len(folds), folds, configs, [teacher_experiment] * len(folds)))
    predictions = pd.concat(results, ignore_index=True)
    save_predictions(predictions, experiment, protocol)
    (MODELS_DIR / experiment).mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / experiment / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN on every fold of a protocol.")
    parser.add_argument("--experiment", required=True, help="name used for checkpoints and predictions")
    parser.add_argument("--model", default="dscnn")
    parser.add_argument("--protocol", choices=PROTOCOLS, default=PROTOCOLS[0])
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--teacher", default=None, help="experiment whose fold models are used as teachers")
    parser.add_argument("--normalization", choices=("window", "frequency"), default="window")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    config = TrainConfig(model=args.model, epochs=args.epochs, normalization=args.normalization)
    run_experiment(args.experiment, args.protocol, config, args.jobs, args.teacher)
    print(f"Done: {args.experiment} / {args.protocol}")


if __name__ == "__main__":
    main()
