"""Hand-crafted features for the classical baseline.

One feature vector per *recording*, computed on the preprocessed signal
(25-400 Hz, 1 kHz, z-scored; see ``src.preprocessing``). The features follow
the three families of the project brief:

* time domain: zero-crossing rate, skewness, kurtosis, statistics of the
  envelope, and envelope autocorrelation (rhythm regularity and heart period);
* frequency domain (Welch PSD): relative energy in 7 bands, spectral centroid,
  spread, entropy, flatness, roll-off, dominant and median frequency;
* cepstral: mean and standard deviation of 13 MFCCs.

Nothing is fitted here, so the features can be computed once for every
recording without leakage. (Feature scaling is fitted later, on the training
fold only, inside the scikit-learn pipeline.)
"""

from __future__ import annotations

import librosa
import numpy as np
import pandas as pd
from scipy.signal import hilbert, welch
from scipy.stats import kurtosis, skew

SAMPLE_RATE_HZ = 1000
BANDS_HZ = ((25, 50), (50, 75), (75, 100), (100, 150), (150, 200), (200, 300), (300, 400))
ENVELOPE_RATE_HZ = 50  # envelope is smoothed and decimated to 50 Hz
HEART_PERIOD_RANGE_S = (0.3, 2.0)  # 30 to 200 beats per minute
N_MFCC = 13


def _envelope(signal: np.ndarray) -> np.ndarray:
    """Hilbert amplitude envelope, averaged over 20 ms blocks (-> 50 Hz)."""
    amplitude = np.abs(hilbert(signal))
    block = SAMPLE_RATE_HZ // ENVELOPE_RATE_HZ
    n_blocks = len(amplitude) // block
    return amplitude[: n_blocks * block].reshape(n_blocks, block).mean(axis=1)


def time_domain_features(signal: np.ndarray) -> dict[str, float]:
    envelope = _envelope(signal)
    median = np.median(envelope)
    centred = envelope - envelope.mean()
    autocorr = np.correlate(centred, centred, mode="full")[len(centred) - 1 :]
    autocorr = autocorr / autocorr[0]
    low, high = (int(s * ENVELOPE_RATE_HZ) for s in HEART_PERIOD_RANGE_S)
    best_lag = low + int(np.argmax(autocorr[low : high + 1]))
    return {
        "zcr": float(np.mean(np.signbit(signal[1:]) != np.signbit(signal[:-1]))),
        "skewness": float(skew(signal)),
        "kurtosis": float(kurtosis(signal)),
        "envelope_cv": float(envelope.std() / envelope.mean()),
        "envelope_p90_over_median": float(np.percentile(envelope, 90) / median),
        "envelope_p99_over_median": float(np.percentile(envelope, 99) / median),
        "autocorr_peak": float(autocorr[best_lag]),  # 1 = perfectly regular rhythm
        "heart_period_s": best_lag / ENVELOPE_RATE_HZ,
    }


def frequency_domain_features(signal: np.ndarray) -> dict[str, float]:
    freqs, psd = welch(signal, fs=SAMPLE_RATE_HZ, nperseg=512)
    in_band = (freqs >= BANDS_HZ[0][0]) & (freqs <= BANDS_HZ[-1][1])
    freqs, psd = freqs[in_band], psd[in_band]
    p = psd / psd.sum()
    centroid = float(np.sum(freqs * p))
    cumulative = np.cumsum(p)
    features = {
        f"band_{low}_{high}Hz": float(p[(freqs >= low) & (freqs < high)].sum()) for low, high in BANDS_HZ
    }
    features.update(
        {
            "spectral_centroid_hz": centroid,
            "spectral_spread_hz": float(np.sqrt(np.sum((freqs - centroid) ** 2 * p))),
            "spectral_entropy": float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p))),
            "spectral_flatness": float(np.exp(np.mean(np.log(psd + 1e-12))) / np.mean(psd)),
            "rolloff85_hz": float(freqs[np.searchsorted(cumulative, 0.85)]),
            "rolloff95_hz": float(freqs[np.searchsorted(cumulative, 0.95)]),
            "dominant_freq_hz": float(freqs[np.argmax(psd)]),
            "median_freq_hz": float(freqs[np.searchsorted(cumulative, 0.5)]),
        }
    )
    return features


def mfcc_features(signal: np.ndarray) -> dict[str, float]:
    mfcc = librosa.feature.mfcc(
        y=np.asarray(signal, dtype=np.float32),
        sr=SAMPLE_RATE_HZ,
        n_mfcc=N_MFCC,
        n_fft=128,
        win_length=64,
        hop_length=20,
        n_mels=24,
        fmin=25,
        fmax=400,
    )
    features = {f"mfcc{i}_mean": float(v) for i, v in enumerate(mfcc.mean(axis=1))}
    features.update({f"mfcc{i}_std": float(v) for i, v in enumerate(mfcc.std(axis=1))})
    return features


def extract_features(signal: np.ndarray) -> dict[str, float]:
    """All features of one preprocessed recording."""
    signal = np.asarray(signal, dtype=np.float64)
    return {**time_domain_features(signal), **frequency_domain_features(signal), **mfcc_features(signal)}


def extract_feature_table(signals: dict[str, np.ndarray], record_ids: list[str]) -> pd.DataFrame:
    """Feature table indexed by ``record_id`` (one row per recording)."""
    rows = {record_id: extract_features(signals[record_id]) for record_id in record_ids}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("record_id")
