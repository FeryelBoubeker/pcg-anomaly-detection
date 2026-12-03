"""Metadata loading for the PhysioNet/CinC Challenge 2016 heart-sound dataset.

The raw data lives in ``data/raw/training-{a..f}/``. Each folder is an
independent database collected by a different research team (different
country, stethoscope and patient population). For every folder we read:

* ``REFERENCE-SQI.csv`` -> ``record_id, label (1 = abnormal, -1 = normal),
  signal quality (1 = good, 0 = poor)``
* the ``.wav`` header only (sample rate and number of samples), so that no
  audio signal is loaded into memory.

The ``data/raw/validation/`` folder is deliberately ignored: it is a byte-for-byte
copy of 301 training recordings and is NOT independent data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

DATABASES: tuple[str, ...] = ("a", "b", "c", "d", "e", "f")
EXPECTED_SAMPLE_RATE_HZ = 2000

# Binary label encoding used everywhere in the project (the raw files use 1 / -1).
LABEL_ABNORMAL = 1
LABEL_NORMAL = 0
_RAW_LABEL_TO_BINARY = {1: LABEL_ABNORMAL, -1: LABEL_NORMAL}

METADATA_COLUMNS = [
    "record_id",
    "database",
    "label",
    "is_good_quality",
    "sample_rate_hz",
    "n_samples",
    "duration_s",
    "wav_path",
]


def _load_database_metadata(raw_dir: Path, database: str) -> pd.DataFrame:
    """Return the metadata table of one database folder (``training-<database>``)."""
    folder = raw_dir / f"training-{database}"
    reference = pd.read_csv(
        folder / "REFERENCE-SQI.csv",
        header=None,
        names=["record_id", "raw_label", "quality"],
        dtype={"record_id": str},
    )

    unknown_labels = set(reference["raw_label"]) - set(_RAW_LABEL_TO_BINARY)
    if unknown_labels:
        raise ValueError(f"training-{database}: unexpected labels {unknown_labels}")

    rows = []
    for record in reference.itertuples(index=False):
        wav_path = folder / f"{record.record_id}.wav"
        if not wav_path.is_file():
            raise FileNotFoundError(f"Missing recording listed in REFERENCE-SQI.csv: {wav_path}")
        info = sf.info(wav_path)  # reads the header only
        rows.append(
            {
                "record_id": record.record_id,
                "database": database,
                "label": _RAW_LABEL_TO_BINARY[record.raw_label],
                "is_good_quality": bool(record.quality == 1),
                "sample_rate_hz": info.samplerate,
                "n_samples": info.frames,
                "duration_s": info.frames / info.samplerate,
                "wav_path": wav_path.relative_to(raw_dir).as_posix(),
            }
        )
    return pd.DataFrame(rows, columns=METADATA_COLUMNS)


def load_metadata(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Build one metadata row per training recording (3240 rows for the full dataset).

    Columns:
        record_id        e.g. ``"a0001"`` (unique across databases)
        database         source database, one of ``DATABASES``
        label            ``LABEL_ABNORMAL`` (1) or ``LABEL_NORMAL`` (0)
        is_good_quality  ``False`` for recordings flagged as poor quality (SQI = 0)
        sample_rate_hz   always ``EXPECTED_SAMPLE_RATE_HZ`` (checked)
        n_samples        number of audio samples
        duration_s       recording duration in seconds
        wav_path         path relative to ``raw_dir``
    """
    raw_dir = Path(raw_dir)
    metadata = pd.concat(
        [_load_database_metadata(raw_dir, db) for db in DATABASES], ignore_index=True
    )

    if metadata["record_id"].duplicated().any():
        duplicates = metadata.loc[metadata["record_id"].duplicated(), "record_id"].tolist()
        raise ValueError(f"Duplicated record ids: {duplicates[:10]}")

    wrong_rate = metadata["sample_rate_hz"] != EXPECTED_SAMPLE_RATE_HZ
    if wrong_rate.any():
        raise ValueError(
            f"{wrong_rate.sum()} recordings are not sampled at {EXPECTED_SAMPLE_RATE_HZ} Hz"
        )

    return metadata


def load_recording(wav_path: str | Path, raw_dir: Path = RAW_DATA_DIR) -> np.ndarray:
    """Load one recording as a 1-D float32 array with values in [-1, 1).

    Args:
        wav_path: path relative to ``raw_dir``, as stored in the ``wav_path``
            column of ``load_metadata()`` (e.g. ``"training-a/a0001.wav"``).
        raw_dir: root of the raw dataset.

    Raises:
        ValueError: if the file is not mono or not sampled at ``EXPECTED_SAMPLE_RATE_HZ``.
    """
    audio, sample_rate = sf.read(Path(raw_dir) / wav_path, dtype="float32")
    if sample_rate != EXPECTED_SAMPLE_RATE_HZ:
        raise ValueError(f"{wav_path}: sampled at {sample_rate} Hz, expected {EXPECTED_SAMPLE_RATE_HZ}")
    if audio.ndim != 1:
        raise ValueError(f"{wav_path}: expected a mono recording, got shape {audio.shape}")
    return audio
