"""Exact duplicate rows and entity / group overlap between train and test."""

from __future__ import annotations

from typing import Iterable, Optional

import pandas as pd

from ml_leakcheck._utils import as_list, require_columns, select_features
from ml_leakcheck.core.report import CheckResult, Status

_SAMPLE_SIZE = 10


def _row_hashes(df: pd.DataFrame) -> pd.Series:
    # Normalise dtypes so that e.g. int 1 and float 1.0 hash identically.
    normalised = df.copy()
    for col in normalised.columns:
        if pd.api.types.is_numeric_dtype(normalised[col]) and not pd.api.types.is_bool_dtype(
            normalised[col]
        ):
            normalised[col] = normalised[col].astype(float)
    return pd.util.hash_pandas_object(normalised, index=False)


def check_duplicates(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    exclude: Optional[Iterable[str]] = None,
    fail_ratio: float = 0.01,
) -> CheckResult:
    """Detect test rows that also appear (exactly) in the train set.

    Parameters
    ----------
    columns:
        Columns used to compare rows. Defaults to every column shared by both frames
        minus ``exclude``.
    exclude:
        Columns to ignore (typically the target, row ids, timestamps).
    fail_ratio:
        Share of duplicated test rows above which the check FAILs. Any duplicate
        below that ratio produces a WARN.
    """
    cols = select_features(train, test, features=columns, exclude=exclude)
    name = "duplicate_rows"
    if not cols:
        return CheckResult(name, Status.SKIP, "No common columns to compare.")
    if len(test) == 0 or len(train) == 0:
        return CheckResult(name, Status.SKIP, "Train or test set is empty.")

    train_hashes = set(_row_hashes(train[cols]).tolist())
    test_hashes = _row_hashes(test[cols])
    mask = test_hashes.isin(train_hashes).to_numpy()
    n_dup = int(mask.sum())
    ratio = n_dup / len(test)
    metrics = {
        "duplicate_ratio": round(ratio, 6),
        "duplicate_rows": n_dup,
        "test_rows": len(test),
        "compared_columns": len(cols),
    }
    sample_index = [str(i) for i in test.index[mask][:_SAMPLE_SIZE]]

    if n_dup == 0:
        return CheckResult(name, Status.PASS, "No exact duplicate rows between train and test.",
                           metrics=metrics)
    status = Status.FAIL if ratio >= fail_ratio else Status.WARN
    return CheckResult(
        name,
        status,
        f"{n_dup} test rows ({ratio:.2%}) are exact copies of train rows.",
        metrics=metrics,
        offending=sample_index,
        suggestion="Deduplicate the dataset before splitting (e.g. `df.drop_duplicates()`), "
        "or split by a group key so identical records land in the same fold.",
    )


def check_entity_overlap(
    train: pd.DataFrame,
    test: pd.DataFrame,
    entity_col: Iterable[str] | str,
    fail_ratio: float = 0.0,
) -> CheckResult:
    """Detect entities/groups (``customer_id``, ``user_id``...) present in both splits.

    ``entity_col`` can be a single column or a list of columns forming a composite key.
    The check FAILs when the share of overlapping test entities is greater than
    ``fail_ratio`` (default: any overlap fails).
    """
    cols = as_list(entity_col)
    label = "+".join(cols)
    name = f"entity_overlap[{label}]"
    require_columns(train, cols, "train")
    require_columns(test, cols, "test")

    def keys(df: pd.DataFrame) -> pd.Series:
        if len(cols) == 1:
            return df[cols[0]].dropna().astype(str)
        return df[cols].dropna().astype(str).agg("||".join, axis=1)

    train_ids = set(keys(train).unique())
    test_ids = pd.Series(keys(test).unique())
    if test_ids.empty:
        return CheckResult(name, Status.SKIP, f"No non-null values in '{label}' for test set.")

    shared = test_ids[test_ids.isin(train_ids)]
    n_shared = int(shared.size)
    ratio = n_shared / int(test_ids.size)
    metrics = {
        "overlap_ratio": round(ratio, 6),
        "shared_entities": n_shared,
        "test_entities": int(test_ids.size),
        "train_entities": len(train_ids),
    }
    if n_shared == 0:
        return CheckResult(name, Status.PASS, f"No '{label}' value appears in both train and test.",
                           metrics=metrics)
    status = Status.FAIL if ratio > fail_ratio else Status.WARN
    return CheckResult(
        name,
        status,
        f"{n_shared} of {test_ids.size} test entities ({ratio:.2%}) in '{label}' also appear in "
        "train.",
        metrics=metrics,
        offending=shared.head(_SAMPLE_SIZE).tolist(),
        suggestion="Use a group-aware split (`GroupShuffleSplit`, `GroupKFold`, "
        "`StratifiedGroupKFold`) so each entity lives in exactly one split.",
    )
