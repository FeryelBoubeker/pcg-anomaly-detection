"""Tests for src.features on synthetic signals with known properties."""

import numpy as np
import pytest

from src.features import BANDS_HZ, extract_features, frequency_domain_features, time_domain_features

FS = 1000


def heartbeat_like(period_s: float = 0.8, duration_s: float = 20.0, tone_hz: float = 60.0) -> np.ndarray:
    """Short 60 Hz bursts every ``period_s`` seconds plus a little noise."""
    t = np.arange(int(duration_s * FS)) / FS
    bursts = (np.mod(t, period_s) < 0.08).astype(float)
    rng = np.random.default_rng(0)
    return bursts * np.sin(2 * np.pi * tone_hz * t) + 0.01 * rng.normal(size=t.size)


def test_heart_period_is_recovered():
    features = time_domain_features(heartbeat_like(period_s=0.8))
    assert features["heart_period_s"] == pytest.approx(0.8, abs=0.02)
    assert features["autocorr_peak"] > 0.8


def test_band_energies_and_dominant_frequency():
    t = np.arange(10 * FS) / FS
    features = frequency_domain_features(np.sin(2 * np.pi * 120 * t))
    bands = [features[f"band_{lo}_{hi}Hz"] for lo, hi in BANDS_HZ]
    assert sum(bands) == pytest.approx(1, abs=0.01)
    assert features["band_100_150Hz"] > 0.95
    assert features["dominant_freq_hz"] == pytest.approx(120, abs=2)
    assert features["spectral_centroid_hz"] == pytest.approx(120, abs=5)


def test_extract_features_is_finite_and_complete():
    features = extract_features(heartbeat_like())
    assert len(features) == 49
    assert all(np.isfinite(v) for v in features.values())
