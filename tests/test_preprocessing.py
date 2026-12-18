"""Tests for src.preprocessing."""

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from src.dataset import load_metadata, load_recording
from src.preprocessing import (
    LogSpectrogram,
    PreprocessingConfig,
    WindowConfig,
    bandpass_filter,
    build_processed_dataset,
    frame_windows,
    load_processed_dataset,
    preprocess_signal,
    resample,
    zscore_normalize,
)
from tests.conftest import requires_processed_data, requires_raw_data

FS = 2000


def sine(freq_hz: float, duration_s: float = 4.0, fs: int = FS) -> np.ndarray:
    t = np.arange(int(duration_s * fs)) / fs
    return np.sin(2 * np.pi * freq_hz * t).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x[len(x) // 4 : -len(x) // 4] ** 2)))  # ignore edges


@pytest.mark.parametrize("freq_hz, kept", [(5, False), (100, True), (250, True), (800, False)])
def test_bandpass_keeps_band_and_removes_outside(freq_hz, kept):
    x = sine(freq_hz)
    gain = rms(bandpass_filter(x, FS, 25, 400)) / rms(x)
    assert gain > 0.9 if kept else gain < 0.05


def test_bandpass_is_zero_phase():
    # A zero-phase filter has a symmetric impulse response centred on the impulse:
    # S1/S2 are not shifted in time.
    impulse = np.zeros(8001, dtype=np.float32)
    impulse[4000] = 1
    y = bandpass_filter(impulse, FS, 25, 400)
    assert int(np.argmax(np.abs(y))) == 4000
    np.testing.assert_allclose(y[4000 - 500 : 4000], y[4001 : 4501][::-1], atol=1e-6)


def test_bandpass_rejects_invalid_band():
    with pytest.raises(ValueError):
        bandpass_filter(sine(100), FS, 400, 25)
    with pytest.raises(ValueError):
        bandpass_filter(sine(100), FS, 25, 1200)


def test_resample_halves_length_and_keeps_frequency():
    y = resample(sine(100), 2000, 1000)
    assert len(y) == 4000 and y.dtype == np.float32
    spectrum = np.abs(np.fft.rfft(y))
    assert np.fft.rfftfreq(len(y), 1 / 1000)[np.argmax(spectrum)] == pytest.approx(100, abs=0.5)


def test_zscore_normalize():
    y = zscore_normalize(3 * sine(100) + 5)
    assert abs(y.mean()) < 1e-5 and y.std() == pytest.approx(1, abs=1e-4)
    with pytest.raises(ValueError):
        zscore_normalize(np.ones(100, dtype=np.float32))


def test_preprocess_signal_output():
    rng = np.random.default_rng(0)
    y = preprocess_signal(rng.normal(size=10 * FS).astype(np.float32))
    assert len(y) == 10_000 and y.dtype == np.float32
    assert y.std() == pytest.approx(1, abs=1e-4)


def test_frame_windows():
    windows = frame_windows(np.arange(10, dtype=np.float32), window_samples=4, hop_samples=3)
    np.testing.assert_array_equal(windows, [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]])
    with pytest.raises(ValueError):
        frame_windows(np.arange(3, dtype=np.float32), 4, 1)


def test_log_spectrogram_shape_normalisation_and_peak():
    config = WindowConfig()
    frontend = LogSpectrogram(config)
    t = np.arange(config.window_samples) / config.sample_rate_hz
    batch = torch.tensor(np.stack([np.sin(2 * np.pi * 100 * t), np.sin(2 * np.pi * 300 * t)]), dtype=torch.float32)
    out = frontend(batch)
    assert out.shape == (2, 1, frontend.n_freq_bins, frontend.n_frames) == (2, 1, 48, 144)
    assert torch.allclose(out.mean(dim=(1, 2, 3)), torch.zeros(2), atol=1e-4)
    bin_hz = config.sample_rate_hz / config.stft_n_fft
    kept_freqs = frontend.keep_bins.numpy() * bin_hz
    assert kept_freqs.min() >= 25 and kept_freqs.max() <= 400
    peaks = kept_freqs[out[:, 0].mean(dim=2).argmax(dim=1).numpy()]
    np.testing.assert_allclose(peaks, [100, 300], atol=bin_hz)


def test_cache_round_trip_and_config_check(tmp_path):
    raw = tmp_path / "raw"
    (raw / "training-a").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for record_id in ("a0001", "a0002"):
        sf.write(raw / "training-a" / f"{record_id}.wav", rng.uniform(-0.5, 0.5, 6 * FS), FS, subtype="PCM_16")
    metadata = pd.DataFrame(
        {"record_id": ["a0001", "a0002"], "sample_rate_hz": [FS, FS],
         "wav_path": ["training-a/a0001.wav", "training-a/a0002.wav"]}
    )
    build_processed_dataset(metadata, tmp_path / "processed", raw_dir=raw)
    signals = load_processed_dataset(tmp_path / "processed")
    expected = preprocess_signal(load_recording("training-a/a0002.wav", raw))
    np.testing.assert_array_equal(signals["a0002"], expected)
    with pytest.raises(ValueError, match="Rebuild"):
        load_processed_dataset(tmp_path / "processed", PreprocessingConfig(band_high_hz=300))


@requires_raw_data
@requires_processed_data
def test_real_cache_matches_recomputation():
    metadata = load_metadata()
    signals = load_processed_dataset()
    assert set(signals) == set(metadata["record_id"])
    for record in metadata.sample(5, random_state=0).itertuples():
        np.testing.assert_array_equal(signals[record.record_id], preprocess_signal(load_recording(record.wav_path)))
        assert len(signals[record.record_id]) == pytest.approx(record.duration_s * 1000, abs=1)


def test_frequency_normalisation_removes_a_fixed_spectral_colouring():
    """A stethoscope that amplifies some frequencies adds a constant to the log-spectrum of
    each bin; per-frequency normalisation must cancel it exactly (up to the STFT)."""
    config = WindowConfig(normalization="frequency")
    frontend = LogSpectrogram(config)
    rng = np.random.default_rng(0)
    x = rng.normal(size=config.window_samples).astype(np.float32)
    coloured = bandpass_filter(np.tile(x, 3), 1000, 40, 120)[config.window_samples : 2 * config.window_samples]
    out = frontend(torch.tensor(np.stack([x, coloured])))
    per_bin_mean = out.mean(dim=3)
    assert torch.allclose(per_bin_mean, torch.zeros_like(per_bin_mean), atol=1e-4)
    with pytest.raises(ValueError):
        WindowConfig(normalization="bad")
