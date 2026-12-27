import numpy as np
import pytest
import soundfile as sf
import torch

from src.predict import predict_file


class ConstantModel(torch.nn.Module):
    """Returns logit 0 (probability 0.5) for every window."""

    def forward(self, x):
        return torch.zeros(len(x), 1)


def write_noise(path, rate):
    sf.write(path, 0.1 * np.random.default_rng(0).standard_normal(5 * rate), rate)


@pytest.mark.parametrize("threshold, expected", [(0.4, "abnormal"), (0.6, "normal")])
def test_predict_file(tmp_path, monkeypatch, threshold, expected):
    write_noise(tmp_path / "x.wav", 2000)
    monkeypatch.chdir(tmp_path)
    score, decision = predict_file(ConstantModel(), "x.wav", threshold)
    assert score == pytest.approx(0.5)
    assert decision == expected


def test_wrong_sample_rate_is_rejected(tmp_path):
    write_noise(tmp_path / "x.wav", 8000)
    with pytest.raises(ValueError):
        predict_file(ConstantModel(), tmp_path / "x.wav", 0.5)
