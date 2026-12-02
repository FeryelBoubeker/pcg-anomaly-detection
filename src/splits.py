"""Train / validation / test split protocols for the PCG dataset.

Two complementary evaluation protocols are provided. Both split at the
*recording* level, so windows cut from one recording can never end up in two
different roles (no segmentation leakage).

1. Stratified hold-out + cross-validation  (``PROTOCOL_STRATIFIED_HOLDOUT_CV``)
   * 20 % of the recordings form a locked **test** set, stratified by
     ``database x label`` so that every database and both classes are
     represented in the same proportions as in the full dataset.
   * The remaining 80 % (the development set) is divided into 5 stratified
     cross-validation folds. Fold ``k`` uses part ``k`` as **validation** and
     the 4 other parts as **train**. The test set is identical in every fold.
   * Use it to compare models, preprocessing and compression levels.
   * Limitation: there are no patient IDs, and a patient may have up to six
     recordings, so the same patient can appear in train and test.

2. Leave-one-database-out  (``PROTOCOL_LEAVE_ONE_DATABASE_OUT``)
   * One fold per database: the whole database is the **test** set, the
     other five databases are split into **train** / **validation**
     (stratified by ``database x label``).
   * Each patient belongs to exactly one database, so train and test never
     share a patient. It measures generalisation to an unseen recording site
     and stethoscope.
   * Limitation: train and validation can still share patients, which may make
     the validation score (used for early stopping / thresholds) optimistic.

Run ``python -m src.splits`` from the project root to (re)generate the split
files in ``data/splits/``. Experiments should load those files with
``load_folds`` rather than re-splitting, so every experiment sees the exact
same recordings.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.dataset import LABEL_ABNORMAL, PROJECT_ROOT, RAW_DATA_DIR, load_metadata

PROTOCOL_STRATIFIED_HOLDOUT_CV = "stratified_holdout_cv"
PROTOCOL_LEAVE_ONE_DATABASE_OUT = "leave_one_database_out"
PROTOCOLS = (PROTOCOL_STRATIFIED_HOLDOUT_CV, PROTOCOL_LEAVE_ONE_DATABASE_OUT)

ROLES = ("train", "val", "test")
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"

DEFAULT_SEED = 42
DEFAULT_TEST_FRACTION = 0.2
DEFAULT_N_CV_FOLDS = 5
DEFAULT_VAL_FRACTION = 0.2


@dataclass(frozen=True)
class Fold:
    """One train / validation / test assignment of recording ids."""

    protocol: str
    name: str
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    test_ids: tuple[str, ...]

    def ids(self, role: str) -> tuple[str, ...]:
        """Return the record ids of ``role`` (``"train"``, ``"val"`` or ``"test"``)."""
        if role not in ROLES:
            raise ValueError(f"Unknown role {role!r}, expected one of {ROLES}")
        return getattr(self, f"{role}_ids")


def _stratification_key(metadata: pd.DataFrame) -> pd.Series:
    """Combine database and label, e.g. ``"e_1"``, so both are kept balanced."""
    return metadata["database"] + "_" + metadata["label"].astype(str)


def _sorted_tuple(ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(ids))


def make_stratified_holdout_cv_folds(
    metadata: pd.DataFrame,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    n_cv_folds: int = DEFAULT_N_CV_FOLDS,
    seed: int = DEFAULT_SEED,
) -> list[Fold]:
    """Build the stratified hold-out test set and the cross-validation folds.

    Returns ``n_cv_folds`` folds named ``cv_fold_0`` ... that share the same test set.
    """
    dev, test = train_test_split(
        metadata,
        test_size=test_fraction,
        stratify=_stratification_key(metadata),
        random_state=seed,
    )
    test_ids = _sorted_tuple(test["record_id"])

    cross_validator = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)
    folds = []
    for fold_index, (train_rows, val_rows) in enumerate(
        cross_validator.split(dev, _stratification_key(dev))
    ):
        folds.append(
            Fold(
                protocol=PROTOCOL_STRATIFIED_HOLDOUT_CV,
                name=f"cv_fold_{fold_index}",
                train_ids=_sorted_tuple(dev["record_id"].iloc[train_rows]),
                val_ids=_sorted_tuple(dev["record_id"].iloc[val_rows]),
                test_ids=test_ids,
            )
        )
    return folds


def make_leave_one_database_out_folds(
    metadata: pd.DataFrame,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = DEFAULT_SEED,
) -> list[Fold]:
    """Build one fold per database, named ``test_database_<x>``.

    The held-out database is the test set; the remaining databases are split
    into train / validation with stratification by ``database x label``.
    """
    folds = []
    for database in sorted(metadata["database"].unique()):
        held_out = metadata["database"] == database
        remaining = metadata.loc[~held_out]
        train, val = train_test_split(
            remaining,
            test_size=val_fraction,
            stratify=_stratification_key(remaining),
            random_state=seed,
        )
        folds.append(
            Fold(
                protocol=PROTOCOL_LEAVE_ONE_DATABASE_OUT,
                name=f"test_database_{database}",
                train_ids=_sorted_tuple(train["record_id"]),
                val_ids=_sorted_tuple(val["record_id"]),
                test_ids=_sorted_tuple(metadata.loc[held_out, "record_id"]),
            )
        )
    return folds


def validate_folds(folds: Sequence[Fold], metadata: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the folds violate any leakage or coverage rule.

    Checks applied to every fold:
        * train, validation and test are non-empty and pairwise disjoint;
        * together they cover every recording of ``metadata`` exactly once.
    Protocol-specific checks:
        * stratified hold-out CV: identical test set in all folds, and the
          validation sets partition the development set;
        * leave-one-database-out: each test set is exactly one whole database,
          and every database is held out exactly once.
    """
    if not folds:
        raise ValueError("No folds to validate")
    protocols = {fold.protocol for fold in folds}
    if len(protocols) != 1 or not protocols <= set(PROTOCOLS):
        raise ValueError(f"Folds must share one known protocol, got {protocols}")
    protocol = protocols.pop()

    all_ids = set(metadata["record_id"])
    for fold in folds:
        role_sets = {role: set(fold.ids(role)) for role in ROLES}
        for role, ids in role_sets.items():
            if not ids:
                raise ValueError(f"{fold.name}: the {role} set is empty")
        for first, second in [("train", "val"), ("train", "test"), ("val", "test")]:
            overlap = role_sets[first] & role_sets[second]
            if overlap:
                raise ValueError(
                    f"{fold.name}: {len(overlap)} recordings are in both {first} and {second}"
                )
        covered = set().union(*role_sets.values())
        if covered != all_ids:
            raise ValueError(
                f"{fold.name}: {len(all_ids - covered)} recordings unassigned, "
                f"{len(covered - all_ids)} unknown recordings"
            )

    if protocol == PROTOCOL_STRATIFIED_HOLDOUT_CV:
        test_ids = set(folds[0].test_ids)
        if any(set(fold.test_ids) != test_ids for fold in folds):
            raise ValueError("The hold-out test set differs between CV folds")
        val_ids = [set(fold.val_ids) for fold in folds]
        if sum(len(ids) for ids in val_ids) != len(set().union(*val_ids)):
            raise ValueError("A recording is used for validation in more than one CV fold")
        if set().union(*val_ids) != all_ids - test_ids:
            raise ValueError("The CV validation sets do not cover the development set")

    if protocol == PROTOCOL_LEAVE_ONE_DATABASE_OUT:
        database_of = metadata.set_index("record_id")["database"]
        held_out = []
        for fold in folds:
            test_databases = set(database_of[list(fold.test_ids)])
            if len(test_databases) != 1:
                raise ValueError(f"{fold.name}: test set mixes databases {test_databases}")
            database = test_databases.pop()
            if len(fold.test_ids) != int((database_of == database).sum()):
                raise ValueError(f"{fold.name}: test set is not the whole database {database}")
            held_out.append(database)
        if sorted(held_out) != sorted(metadata["database"].unique()):
            raise ValueError(f"Each database must be held out exactly once, got {held_out}")


def summarize_folds(folds: Sequence[Fold], metadata: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (fold, role) with sizes, class balance and databases."""
    indexed = metadata.set_index("record_id")
    rows = []
    for fold in folds:
        for role in ROLES:
            subset = indexed.loc[list(fold.ids(role))]
            n_abnormal = int((subset["label"] == LABEL_ABNORMAL).sum())
            rows.append(
                {
                    "fold": fold.name,
                    "role": role,
                    "n_recordings": len(subset),
                    "n_abnormal": n_abnormal,
                    "pct_abnormal": round(100 * n_abnormal / len(subset), 1),
                    "pct_poor_quality": round(100 * (~subset["is_good_quality"]).mean(), 1),
                    "databases": "".join(sorted(subset["database"].unique())),
                }
            )
    return pd.DataFrame(rows)


def save_folds(folds: Sequence[Fold], path: Path, parameters: dict) -> None:
    """Save folds as a long CSV (``protocol, fold, role, record_id``) plus a JSON
    file next to it recording the parameters used to generate them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"protocol": fold.protocol, "fold": fold.name, "role": role, "record_id": record_id}
        for fold in folds
        for role in ROLES
        for record_id in fold.ids(role)
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(parameters, indent=2) + "\n")


def load_folds(path: Path) -> list[Fold]:
    """Load folds written by ``save_folds``, in their original order."""
    table = pd.read_csv(path, dtype=str)
    folds = []
    for fold_name in table["fold"].unique():  # unique() keeps file order
        fold_rows = table[table["fold"] == fold_name]
        ids_by_role = {
            role: _sorted_tuple(fold_rows.loc[fold_rows["role"] == role, "record_id"])
            for role in ROLES
        }
        folds.append(
            Fold(
                protocol=fold_rows["protocol"].iloc[0],
                name=fold_name,
                train_ids=ids_by_role["train"],
                val_ids=ids_by_role["val"],
                test_ids=ids_by_role["test"],
            )
        )
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=SPLITS_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument("--n-cv-folds", type=int, default=DEFAULT_N_CV_FOLDS)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    args = parser.parse_args()

    metadata = load_metadata(args.raw_dir)
    protocol_folds = {
        PROTOCOL_STRATIFIED_HOLDOUT_CV: (
            make_stratified_holdout_cv_folds(
                metadata, args.test_fraction, args.n_cv_folds, args.seed
            ),
            {"seed": args.seed, "test_fraction": args.test_fraction, "n_cv_folds": args.n_cv_folds},
        ),
        PROTOCOL_LEAVE_ONE_DATABASE_OUT: (
            make_leave_one_database_out_folds(metadata, args.val_fraction, args.seed),
            {"seed": args.seed, "val_fraction": args.val_fraction},
        ),
    }

    with pd.option_context("display.width", 200, "display.max_rows", 100):
        for protocol, (folds, parameters) in protocol_folds.items():
            validate_folds(folds, metadata)
            path = args.out_dir / f"{protocol}.csv"
            save_folds(folds, path, {"protocol": protocol, **parameters})
            if load_folds(path) != folds:
                raise RuntimeError(f"Round-trip check failed for {path}")
            print(f"\n=== {protocol} -> {path}")
            print(summarize_folds(folds, metadata).to_string(index=False))


if __name__ == "__main__":
    main()
