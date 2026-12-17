"""Tests for src.splits: the leakage guards and the saved split files."""

from dataclasses import replace

import pytest

from src.dataset import load_metadata
from src.splits import (
    PROTOCOL_LEAVE_ONE_DATABASE_OUT,
    PROTOCOL_STRATIFIED_HOLDOUT_CV,
    SPLITS_DIR,
    load_folds,
    make_leave_one_database_out_folds,
    make_stratified_holdout_cv_folds,
    validate_folds,
)
from tests.conftest import requires_raw_data

pytestmark = requires_raw_data


@pytest.fixture(scope="module")
def metadata():
    return load_metadata()


@pytest.fixture(scope="module")
def cv_folds(metadata):
    return make_stratified_holdout_cv_folds(metadata)


def test_generated_folds_are_valid(metadata, cv_folds):
    validate_folds(cv_folds, metadata)
    validate_folds(make_leave_one_database_out_folds(metadata), metadata)
    assert len(cv_folds[0].test_ids) == 648


@pytest.mark.parametrize("protocol", [PROTOCOL_STRATIFIED_HOLDOUT_CV, PROTOCOL_LEAVE_ONE_DATABASE_OUT])
def test_saved_split_files_match_regeneration(metadata, protocol):
    """The committed experiments rely on data/splits/*.csv: they must be reproducible."""
    path = SPLITS_DIR / f"{protocol}.csv"
    if not path.is_file():
        pytest.skip("split files not generated (run `python -m src.splits`)")
    maker = make_stratified_holdout_cv_folds if protocol == PROTOCOL_STRATIFIED_HOLDOUT_CV else make_leave_one_database_out_folds
    assert load_folds(path) == maker(metadata)


def test_leakage_between_train_and_test_is_detected(metadata, cv_folds):
    fold = cv_folds[0]
    leaky = replace(fold, train_ids=fold.train_ids + fold.test_ids[:1])
    with pytest.raises(ValueError, match="both train and test"):
        validate_folds([leaky, *cv_folds[1:]], metadata)


def test_missing_recording_is_detected(metadata, cv_folds):
    fold = cv_folds[0]
    with pytest.raises(ValueError, match="unassigned"):
        validate_folds([replace(fold, train_ids=fold.train_ids[1:]), *cv_folds[1:]], metadata)


def test_different_test_sets_are_detected(metadata, cv_folds):
    fold = cv_folds[1]
    moved = fold.test_ids[0]
    changed = replace(
        fold,
        test_ids=fold.test_ids[1:],
        train_ids=tuple(sorted(fold.train_ids + (moved,))),
    )
    with pytest.raises(ValueError):
        validate_folds([cv_folds[0], changed, *cv_folds[2:]], metadata)


def test_lodo_test_set_must_be_a_whole_database(metadata):
    folds = make_leave_one_database_out_folds(metadata)
    fold = folds[0]
    broken = replace(fold, test_ids=fold.test_ids[1:], train_ids=tuple(sorted(fold.train_ids + fold.test_ids[:1])))
    with pytest.raises(ValueError, match="whole database"):
        validate_folds([broken, *folds[1:]], metadata)
