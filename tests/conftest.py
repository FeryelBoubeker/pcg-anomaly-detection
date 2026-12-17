"""Shared pytest fixtures."""

import pytest

from src.dataset import RAW_DATA_DIR
from src.preprocessing import PROCESSED_DIR

requires_raw_data = pytest.mark.skipif(
    not (RAW_DATA_DIR / "training-a").is_dir(), reason="raw PhysioNet data not available"
)
requires_processed_data = pytest.mark.skipif(
    not (PROCESSED_DIR / "signals.npy").is_file(),
    reason="preprocessed cache missing (run `python -m src.preprocessing`)",
)
