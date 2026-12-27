"""Classify any heart-sound WAV file (mono, 2 kHz, at least 3 s) with a trained model.

Usage::

    python -m src.predict path/to/recording.wav
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.benchmark import fold_thresholds, load_predictions
from src.compression.experiments import load_model
from src.dataset import load_recording
from src.demo import DEFAULT_EXPERIMENT, FOLD, PROTOCOL, classify


def predict_file(model: torch.nn.Module, path: str | Path, threshold: float) -> tuple[float, str]:
    """Probability of 'abnormal' and the decision for one WAV file."""
    # resolve(): a relative path is relative to the current folder, not to data/raw
    score, _ = classify(model, load_recording(Path(path).resolve()))
    return score, "abnormal" if score >= threshold else "normal"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", type=Path)
    args = parser.parse_args()
    if not args.wav.is_file():
        parser.error(f"file not found: {args.wav}")
    torch.set_num_threads(1)

    model = load_model(DEFAULT_EXPERIMENT, PROTOCOL, FOLD)
    threshold = fold_thresholds(load_predictions(DEFAULT_EXPERIMENT, PROTOCOL))[FOLD]
    try:
        score, decision = predict_file(model, args.wav, threshold)
    except ValueError as error:
        parser.error(str(error))
    print(f"P(abnormal) = {score:.3f}  (threshold {threshold:.3f})  ->  {decision}")
    print("Student project, not a medical diagnosis.")


if __name__ == "__main__":
    main()
