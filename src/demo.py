"""Classify heart-sound recordings with a trained (possibly compressed) model.

Demo for the oral presentation: the complete inference chain of the embedded
system, from the raw 2 kHz WAV file to the normal / abnormal decision, on
recordings of the locked test set that no model has seen during training.

Usage::

    python -m src.demo                      # 6 random test recordings
    python -m src.demo --records a0011 e00032
    python -m src.demo --experiment dscnn   # the FP32 reference instead
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from src.benchmark import fold_thresholds, load_predictions
from src.compression.experiments import load_model
from src.dataset import load_metadata, load_recording
from src.preprocessing import LogSpectrogram, WindowConfig, frame_windows, preprocess_signal
from src.splits import SPLITS_DIR, load_folds

PROTOCOL = "stratified_holdout_cv"
FOLD = "cv_fold_0"
DEFAULT_EXPERIMENT = "dscnn_ptq_int8"


@torch.no_grad()
def classify(model: torch.nn.Module, audio: np.ndarray, window: WindowConfig = WindowConfig()) -> tuple[float, int]:
    """Probability of 'abnormal' for one raw 2 kHz recording, and its number of windows."""
    signal = preprocess_signal(audio)
    windows = frame_windows(signal, window.window_samples, window.hop_samples)
    logits = model(LogSpectrogram(window)(torch.from_numpy(windows))).float().numpy().ravel()
    return float(np.mean(1 / (1 + np.exp(-logits)))), len(windows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--records", nargs="*", help="record ids of the locked test set (default: 6 at random)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)

    metadata = load_metadata().set_index("record_id")
    test_ids = load_folds(SPLITS_DIR / f"{PROTOCOL}.csv")[0].test_ids
    records = args.records or list(np.random.default_rng(args.seed).choice(sorted(test_ids), 6, replace=False))
    unseen = [r for r in records if r not in set(test_ids)]
    if unseen:
        parser.error(f"not in the locked test set: {unseen}")

    model = load_model(args.experiment, PROTOCOL, FOLD)
    threshold = fold_thresholds(load_predictions(args.experiment, PROTOCOL))[FOLD]  # chosen on validation data
    print(f"model: {args.experiment} ({FOLD}), decision threshold {threshold:.3f} (selected on validation)\n")
    classify(model, load_recording(metadata.loc[records[0], "wav_path"]))  # warm-up, not timed
    print(f"{'record':<8} {'db':<3} {'length':>7} {'P(abnormal)':>12} {'decision':>9} {'truth':>9} {'time':>9}")
    for record in records:
        row = metadata.loc[record]
        audio = load_recording(row["wav_path"])
        start = time.perf_counter()
        score, n_windows = classify(model, audio)
        elapsed_ms = 1000 * (time.perf_counter() - start)
        decision = "abnormal" if score >= threshold else "normal"
        truth = "abnormal" if row["label"] == 1 else "normal"
        mark = "" if decision == truth else "  <- error"
        print(
            f"{record:<8} {row['database']:<3} {len(audio) / 2000:>6.1f}s {score:>12.3f} {decision:>9} {truth:>9}"
            f" {elapsed_ms:>7.1f}ms{mark}"
        )
    print("\ntime = preprocessing + spectrogram + model for the whole recording, 1 CPU thread (desktop, not an MCU)")


if __name__ == "__main__":
    main()
