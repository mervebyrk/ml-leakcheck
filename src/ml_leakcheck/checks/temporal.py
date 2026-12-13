"""Temporal leakage: train/test cutoff and expanding-window CV fold boundaries."""

from __future__ import annotations

import warnings
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ml_leakcheck._utils import require_columns
from ml_leakcheck.core.report import CheckResult, Status

GapLike = Union[str, pd.Timedelta, int, float, None]


def _to_time(series: pd.Series) -> pd.Series:
    """Parse a time column. Numeric columns (e.g. lap number, epoch) are kept as-is."""
    if pd.api.types.is_datetime64_any_dtype(series):
        s = series
    elif pd.api.types.is_numeric_dtype(series):
        return series
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            s = pd.to_datetime(series, errors="coerce")
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s


def _normalise_gap(gap: GapLike, sample: pd.Series) -> Any:
    if gap is None:
        return None
    if pd.api.types.is_datetime64_any_dtype(sample):
        return pd.Timedelta(gap)
    return gap


def _fmt_time(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def check_temporal_cutoff(
    train: pd.DataFrame,
    test: pd.DataFrame,
    time_col: str,
    min_gap: GapLike = None,
) -> CheckResult:
    """Verify every test timestamp is strictly after the last train timestamp.

    * ``FAIL`` when ``min(test[time_col]) < max(train[time_col])`` (the model sees the future).
    * ``WARN`` when both splits share the boundary timestamp, or when the gap between them is
      smaller than ``min_gap`` (e.g. ``"7D"``), which may leak through rolling/lag features.
    """
    name = "temporal_cutoff"
    require_columns(train, [time_col], "train")
    require_columns(test, [time_col], "test")
    train_t = _to_time(train[time_col]).dropna()
    test_t = _to_time(test[time_col]).dropna()
    if train_t.empty or test_t.empty:
        return CheckResult(name, Status.SKIP, f"'{time_col}' has no parsable values.")

    train_max, test_min = train_t.max(), test_t.min()
    n_before = int((test_t < train_max).sum())
    ratio = n_before / len(test_t)
    metrics = {
        "test_rows_before_train_end": n_before,
        "ratio": round(ratio, 6),
        "train_max": _fmt_time(train_max),
        "test_min": _fmt_time(test_min),
    }
    gap = test_min - train_max
    metrics["gap"] = str(gap)

    if test_min < train_max:
        return CheckResult(
            name,
            Status.FAIL,
            f"{n_before} test rows ({ratio:.2%}) are earlier than the latest train timestamp "
            f"({_fmt_time(train_max)}).",
            metrics=metrics,
            offending=[time_col],
            suggestion=f"Split chronologically: train on `{time_col} <= cutoff`, test on "
            f"`{time_col} > cutoff` (or use `TimeSeriesSplit`).",
        )
    if test_min == train_max:
        return CheckResult(
            name,
            Status.WARN,
            f"Train and test share the boundary timestamp {_fmt_time(train_max)}.",
            metrics=metrics,
            offending=[time_col],
            suggestion="Use a strict inequality at the cutoff so no timestamp is in both splits.",
        )
    threshold = _normalise_gap(min_gap, train_t)
    if threshold is not None and gap < threshold:
        return CheckResult(
            name,
            Status.WARN,
            f"Gap between train and test ({gap}) is smaller than the required {threshold}.",
            metrics=metrics,
            offending=[time_col],
            suggestion="Add an embargo/gap period between train and test to avoid leakage "
            "through lagged or rolling-window features.",
        )
    return CheckResult(name, Status.PASS, "All test timestamps are after the train cutoff.",
                       metrics=metrics)


Fold = Tuple[Sequence[int], Sequence[int]]


def check_temporal_folds(
    data: pd.DataFrame,
    time_col: str,
    folds: Iterable[Fold],
    require_expanding: bool = True,
    min_gap: GapLike = None,
) -> CheckResult:
    """Validate time-series CV folds (positional indices, as yielded by ``cv.split(X)``).

    For each fold the check verifies that ``max(train time) < min(validation time)``
    (FAIL otherwise). With ``require_expanding=True`` it also checks that each fold's train
    window contains the previous one, as in an expanding-window scheme (WARN otherwise).

    Example
    -------
    >>> from sklearn.model_selection import TimeSeriesSplit
    >>> check_temporal_folds(df, "date", TimeSeriesSplit(5).split(df))  # doctest: +SKIP
    """
    name = "temporal_folds"
    require_columns(data, [time_col], "data")
    times = _to_time(data[time_col]).to_numpy()
    folds = [(np.asarray(tr), np.asarray(va)) for tr, va in folds]
    if not folds:
        return CheckResult(name, Status.SKIP, "No folds provided.")

    gap = _normalise_gap(min_gap, _to_time(data[time_col]))
    details: List[dict] = []
    bad_folds: List[str] = []
    warn_folds: List[str] = []
    prev_train: Optional[set] = None
    for i, (tr, va) in enumerate(folds):
        tr_max = pd.Series(times[tr]).max()
        va_min = pd.Series(times[va]).min()
        leaking = int((pd.Series(times[va]) < tr_max).sum())
        problems = []
        status = Status.PASS
        if leaking:
            status = Status.FAIL
            problems.append(f"{leaking} validation rows precede train end")
        elif pd.notna(tr_max) and pd.notna(va_min) and va_min == tr_max:
            status = Status.WARN
            problems.append("train and validation share the boundary timestamp")
        elif gap is not None and (va_min - tr_max) < gap:
            status = Status.WARN
            problems.append(f"gap {va_min - tr_max} < {gap}")
        tr_set = set(tr.tolist())
        if require_expanding and prev_train is not None and not prev_train.issubset(tr_set):
            status = Status.worst([status, Status.WARN])
            problems.append("train window is not expanding")
        if set(va.tolist()) & tr_set:
            status = Status.FAIL
            problems.append("train and validation indices intersect")
        prev_train = tr_set
        if status == Status.FAIL:
            bad_folds.append(str(i))
        elif status == Status.WARN:
            warn_folds.append(str(i))
        details.append({
            "fold": i,
            "status": status.value,
            "train_size": len(tr),
            "valid_size": len(va),
            "train_max": _fmt_time(tr_max),
            "valid_min": _fmt_time(va_min),
            "issues": "; ".join(problems) or "-",
        })

    metrics = {"failing_folds": len(bad_folds), "warning_folds": len(warn_folds),
               "n_folds": len(folds)}
    if bad_folds:
        return CheckResult(
            name, Status.FAIL,
            f"{len(bad_folds)} of {len(folds)} folds validate on data older than their training "
            "window.",
            metrics=metrics, offending=[f"fold {i}" for i in bad_folds], details=details,
            suggestion="Use `sklearn.model_selection.TimeSeriesSplit` (optionally with `gap=`) "
            "on data sorted by time instead of shuffled K-Fold.",
        )
    if warn_folds:
        return CheckResult(
            name, Status.WARN,
            f"{len(warn_folds)} of {len(folds)} folds have a small gap or a non-expanding train "
            "window.",
            metrics=metrics, offending=[f"fold {i}" for i in warn_folds], details=details,
            suggestion="Ensure folds follow an expanding window with an embargo gap.",
        )
    return CheckResult(name, Status.PASS, f"All {len(folds)} folds respect temporal order.",
                       metrics=metrics, details=details)
