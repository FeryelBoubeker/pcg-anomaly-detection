"""Signal preprocessing for PCG recordings.

The pipeline is deliberately simple and *stateless* (nothing is fitted on
data), so it can be applied to any recording without risk of leakage and can
run on a microcontroller:

1. Band-pass 25-400 Hz (4th-order Butterworth, zero-phase).
   * < 25 Hz is mostly recording artefacts (body movement, stethoscope
     handling): 92 % of the energy of poor-quality recordings lies there
     (exploration notebook, finding F3).
   * > 400 Hz carries < 0.07 % of the energy outside database f (F2) and is
     mainly noise; heart sounds and most murmurs lie below 400 Hz.
2. Resample 2000 Hz -> 1000 Hz. After the 400 Hz low-pass the signal has no
   content above the new Nyquist frequency (500 Hz), so this halves the cost of
   every later step without losing information.
3. Per-recording z-score normalisation (amplitudes differ ~10x between
   databases and stethoscopes, F7).
4. Fixed-length windows (3 s, about 3-5 cardiac cycles, F8). Windows of one
   recording always stay in the same split because splitting is done on
   recording ids *before* windowing.
5. Log-power spectrogram restricted to 25-400 Hz, standardised per window
   (``LogSpectrogram``). A linear frequency axis is used instead of a mel axis
   because the mel scale is linear below 1 kHz anyway and would waste most of
   its bands outside the useful range (F6).

Run ``python -m src.preprocessing`` to build the cache of preprocessed signals
in ``data/processed/`` (about 290 MB, git-ignored).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from torch import nn

from src.dataset import EXPECTED_SAMPLE_RATE_HZ, PROJECT_ROOT, RAW_DATA_DIR, load_metadata, load_recording

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class PreprocessingConfig:
    """Every parameter of the signal-level preprocessing (steps 1-3)."""

    band_low_hz: float = 25.0
    band_high_hz: float = 400.0
    filter_order: int = 4
    target_rate_hz: int = 1000


@dataclass(frozen=True)
class WindowConfig:
    """Window and spectrogram parameters (steps 4-5)."""

    window_s: float = 3.0
    hop_s: float = 1.5  # hop between evaluation windows (50 % overlap)
    sample_rate_hz: int = 1000
    stft_window_samples: int = 64  # 64 ms Hann window
    stft_n_fft: int = 128  # zero-padded to 7.8 Hz bins
    stft_hop_samples: int = 20  # 20 ms -> 50 frames / s
    freq_min_hz: float = 25.0
    freq_max_hz: float = 400.0
    # "window": one mean/std per window. "frequency": one mean/std per frequency bin
    # (over time), which removes a stationary spectral colouring such as the
    # frequency response of the stethoscope (like cepstral mean normalisation).
    normalization: str = "window"

    def __post_init__(self) -> None:
        if self.normalization not in ("window", "frequency"):
            raise ValueError(f"Unknown normalization {self.normalization!r}")

    @property
    def window_samples(self) -> int:
        return int(round(self.window_s * self.sample_rate_hz))

    @property
    def hop_samples(self) -> int:
        return int(round(self.hop_s * self.sample_rate_hz))


# --------------------------------------------------------------------------- #
# Signal-level steps (numpy)
# --------------------------------------------------------------------------- #


def bandpass_filter(
    audio: np.ndarray, sample_rate_hz: float, low_hz: float, high_hz: float, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth band-pass filter.

    ``sosfiltfilt`` runs the filter forward and backward, so S1/S2 are not
    shifted in time (no phase distortion) and the effective order is doubled.
    Second-order sections ("sos") are numerically stable, unlike the (b, a) form.
    """
    if not 0 < low_hz < high_hz < sample_rate_hz / 2:
        raise ValueError(f"Invalid band [{low_hz}, {high_hz}] Hz for fs = {sample_rate_hz} Hz")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=sample_rate_hz, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


def resample(audio: np.ndarray, from_rate_hz: int, to_rate_hz: int) -> np.ndarray:
    """Polyphase resampling (includes its own anti-aliasing filter)."""
    if from_rate_hz == to_rate_hz:
        return audio.astype(np.float32)
    divisor = gcd(from_rate_hz, to_rate_hz)
    return resample_poly(audio, to_rate_hz // divisor, from_rate_hz // divisor).astype(np.float32)


def zscore_normalize(audio: np.ndarray) -> np.ndarray:
    """Zero mean, unit standard deviation (per recording, nothing is fitted)."""
    std = float(audio.std())
    if std == 0 or not math.isfinite(std):
        raise ValueError("Cannot normalise a constant or non-finite signal")
    return ((audio - audio.mean()) / std).astype(np.float32)


def preprocess_signal(
    audio: np.ndarray,
    sample_rate_hz: int = EXPECTED_SAMPLE_RATE_HZ,
    config: PreprocessingConfig = PreprocessingConfig(),
) -> np.ndarray:
    """Band-pass -> resample -> z-score. Returns float32 at ``config.target_rate_hz``."""
    filtered = bandpass_filter(
        audio, sample_rate_hz, config.band_low_hz, config.band_high_hz, config.filter_order
    )
    resampled = resample(filtered, sample_rate_hz, config.target_rate_hz)
    return zscore_normalize(resampled)


def frame_windows(signal: np.ndarray, window_samples: int, hop_samples: int) -> np.ndarray:
    """Cut a 1-D signal into overlapping windows, shape ``(n_windows, window_samples)``.

    The trailing samples that do not fill a whole window are dropped. A signal
    shorter than one window raises an error instead of being silently padded
    (every recording of the dataset is >= 5.3 s, longer than the 3 s window).
    """
    if signal.ndim != 1:
        raise ValueError(f"Expected a 1-D signal, got shape {signal.shape}")
    if len(signal) < window_samples:
        raise ValueError(f"Signal of {len(signal)} samples is shorter than one window ({window_samples})")
    windows = np.lib.stride_tricks.sliding_window_view(signal, window_samples)[::hop_samples]
    return np.ascontiguousarray(windows)


# --------------------------------------------------------------------------- #
# Spectrogram front-end (torch, used by the CNN)
# --------------------------------------------------------------------------- #


class LogSpectrogram(nn.Module):
    """Waveform windows ``(batch, samples)`` -> ``(batch, 1, n_freq, n_frames)``.

    log-power STFT, frequency bins limited to [freq_min_hz, freq_max_hz], then
    each window (or each frequency bin of the window, see
    ``WindowConfig.normalization``) is standardised to zero mean / unit variance (stateless, so no
    statistic is learned from the training data, and robust to gain
    differences between stethoscopes). This module has no trainable weights: it
    is part of the preprocessing, not of the model, and is not quantised.
    """

    def __init__(self, config: WindowConfig = WindowConfig()) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("window", torch.hann_window(config.stft_window_samples), persistent=False)
        bin_hz = config.sample_rate_hz / config.stft_n_fft
        frequencies = torch.arange(config.stft_n_fft // 2 + 1) * bin_hz
        keep = (frequencies >= config.freq_min_hz) & (frequencies <= config.freq_max_hz)
        self.register_buffer("keep_bins", torch.nonzero(keep).squeeze(1), persistent=False)

    @property
    def n_freq_bins(self) -> int:
        return int(self.keep_bins.numel())

    @property
    def n_frames(self) -> int:
        c = self.config
        return 1 + (c.window_samples - c.stft_n_fft) // c.stft_hop_samples

    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        c = self.config
        spectrum = torch.stft(
            waveforms,
            n_fft=c.stft_n_fft,
            hop_length=c.stft_hop_samples,
            win_length=c.stft_window_samples,
            window=self.window,
            center=False,
            return_complex=True,
        )
        power = spectrum.abs().pow(2).index_select(1, self.keep_bins)
        log_power = torch.log(power + 1e-6)
        dims = (1, 2) if c.normalization == "window" else (2,)
        mean = log_power.mean(dim=dims, keepdim=True)
        std = log_power.std(dim=dims, keepdim=True)
        return ((log_power - mean) / (std + 1e-5)).unsqueeze(1)


# --------------------------------------------------------------------------- #
# Cache of preprocessed signals
# --------------------------------------------------------------------------- #


def build_processed_dataset(
    metadata: pd.DataFrame,
    output_dir: Path = PROCESSED_DIR,
    config: PreprocessingConfig = PreprocessingConfig(),
    raw_dir: Path = RAW_DATA_DIR,
) -> None:
    """Preprocess every recording once and store them concatenated in one file.

    Files written:
        ``signals.npy``  all preprocessed signals, concatenated (float32)
        ``index.csv``    record_id, start, n_samples (position in ``signals.npy``)
        ``config.json``  the ``PreprocessingConfig`` used
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    signals, rows, start = [], [], 0
    for record in metadata.itertuples(index=False):
        signal = preprocess_signal(load_recording(record.wav_path, raw_dir), record.sample_rate_hz, config)
        signals.append(signal)
        rows.append({"record_id": record.record_id, "start": start, "n_samples": len(signal)})
        start += len(signal)
    np.save(output_dir / "signals.npy", np.concatenate(signals))
    pd.DataFrame(rows).to_csv(output_dir / "index.csv", index=False)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")


def load_processed_dataset(
    processed_dir: Path = PROCESSED_DIR,
    expected_config: PreprocessingConfig = PreprocessingConfig(),
) -> dict[str, np.ndarray]:
    """Return ``{record_id: preprocessed signal}`` (views into a memory-mapped file).

    Raises if the cache was built with a different configuration, so a stale
    cache can never be used silently.
    """
    processed_dir = Path(processed_dir)
    stored = json.loads((processed_dir / "config.json").read_text())
    if stored != asdict(expected_config):
        raise ValueError(
            f"Cache in {processed_dir} was built with {stored}, expected {asdict(expected_config)}. "
            "Rebuild it with `python -m src.preprocessing`."
        )
    signals = np.load(processed_dir / "signals.npy", mmap_mode="r")
    index = pd.read_csv(processed_dir / "index.csv", dtype={"record_id": str})
    return {
        row.record_id: signals[row.start : row.start + row.n_samples]
        for row in index.itertuples(index=False)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the preprocessed-signal cache.")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    metadata = load_metadata()
    build_processed_dataset(metadata, args.output_dir)
    print(f"Preprocessed {len(metadata)} recordings into {args.output_dir}")


if __name__ == "__main__":
    main()
