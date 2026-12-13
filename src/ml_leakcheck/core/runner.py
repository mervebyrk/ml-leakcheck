"""Main engine orchestrating every dataset-level check."""

from __future__ import annotations

import traceback
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from ml_leakcheck._utils import as_list
from ml_leakcheck.checks.adversarial import check_adversarial
from ml_leakcheck.checks.overlap import check_duplicates, check_entity_overlap
from ml_leakcheck.checks.target import check_target_leakage
from ml_leakcheck.checks.temporal import GapLike, check_temporal_cutoff, check_temporal_folds
from ml_leakcheck.core.report import CheckResult, LeakageReport, Status

AVAILABLE_CHECKS: Tuple[str, ...] = (
    "duplicates",
    "entity_overlap",
    "temporal",
    "target",
    "adversarial",
)


def check_leakage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: Optional[str] = None,
    time_col: Optional[str] = None,
    entity_col: Optional[Iterable[str] | str] = None,
    *,
    checks: Optional[Iterable[str]] = None,
    skip: Optional[Iterable[str]] = None,
    features: Optional[Iterable[str]] = None,
    exclude: Optional[Iterable[str]] = None,
    adversarial_auc_threshold: float = 0.60,
    target_auc_threshold: float = 0.95,
    target_corr_threshold: float = 0.95,
    duplicate_fail_ratio: float = 0.01,
    entity_fail_ratio: float = 0.0,
    min_gap: GapLike = None,
    cv_folds: Optional[Sequence[Tuple[Sequence[int], Sequence[int]]]] = None,
    adversarial_model: str = "auto",
    max_rows: Optional[int] = 20_000,
    random_state: int = 42,
    strict: bool = False,
    raise_errors: bool = False,
) -> LeakageReport:
    """Run every applicable leakage check on a train/test pair.

    Parameters
    ----------
    train, test:
        The two splits as pandas dataframes.
    target:
        Target column name; enables the target-leakage check (computed on ``train``).
    time_col:
        Timestamp column; enables the temporal cutoff check (and ``cv_folds`` validation).
    entity_col:
        Group / entity id column(s) such as ``customer_id``; enables the overlap check.
    checks / skip:
        Restrict (or exclude) the checks to run, among :data:`AVAILABLE_CHECKS`.
    features / exclude:
        Feature columns to analyse. By default every column except target, time and entity.
    adversarial_auc_threshold:
        AUC above which adversarial validation FAILs (default ``0.60``).
    cv_folds:
        Optional time-series CV folds (positional indices into ``train``) to validate.
    strict:
        If ``True`` warnings also make ``report.passed`` false.
    raise_errors:
        Propagate exceptions raised by individual checks instead of reporting them.

    Returns
    -------
    LeakageReport
    """
    if not isinstance(train, pd.DataFrame) or not isinstance(test, pd.DataFrame):
        raise TypeError("`train` and `test` must be pandas DataFrames.")

    selected = list(AVAILABLE_CHECKS) if checks is None else as_list(checks)
    unknown = set(selected) | set(as_list(skip))
    unknown -= set(AVAILABLE_CHECKS)
    if unknown:
        raise ValueError(f"Unknown check(s) {sorted(unknown)}. Available: {AVAILABLE_CHECKS}")
    selected = [c for c in selected if c not in set(as_list(skip))]

    entity_cols = as_list(entity_col)
    meta_cols = [c for c in [target, time_col, *entity_cols] if c]
    excluded = list(dict.fromkeys(as_list(exclude) + meta_cols))
    feature_cols = as_list(features) if features is not None else None

    report = LeakageReport(strict=strict)

    def run(label: str, fn: Callable[[], CheckResult | List[CheckResult]]) -> None:
        try:
            out = fn()
        except Exception as exc:  # noqa: BLE001 - we want to report any failure
            if raise_errors:
                raise
            report.add(CheckResult(
                label, Status.SKIP, f"Check crashed: {type(exc).__name__}: {exc}",
                metrics={"error": type(exc).__name__},
                details=[{"traceback": traceback.format_exc(limit=3)}],
            ))
            return
        report.extend(out if isinstance(out, list) else [out])

    if "duplicates" in selected:
        dup_exclude = [c for c in as_list(exclude) + [target] if c]
        dup_cols = (None if feature_cols is None
                    else [c for c in feature_cols + entity_cols + [time_col] if c])
        run("duplicate_rows", lambda: check_duplicates(
            train, test, columns=dup_cols, exclude=dup_exclude, fail_ratio=duplicate_fail_ratio))

    if "entity_overlap" in selected and entity_cols:
        run("entity_overlap", lambda: check_entity_overlap(
            train, test, entity_cols, fail_ratio=entity_fail_ratio))

    if "temporal" in selected and time_col:
        run("temporal_cutoff", lambda: check_temporal_cutoff(train, test, time_col, min_gap))
        if cv_folds is not None:
            run("temporal_folds", lambda: check_temporal_folds(train, time_col, cv_folds,
                                                               min_gap=min_gap))

    if "target" in selected and target:
        run("target_leakage", lambda: check_target_leakage(
            train, target, features=feature_cols, exclude=excluded,
            auc_threshold=target_auc_threshold, corr_threshold=target_corr_threshold,
            max_rows=max_rows, random_state=random_state))

    if "adversarial" in selected:
        run("adversarial_validation", lambda: check_adversarial(
            train, test, features=feature_cols, exclude=excluded,
            auc_threshold=adversarial_auc_threshold, max_rows=max_rows,
            model=adversarial_model, random_state=random_state,
            group_col=entity_cols[0] if len(entity_cols) == 1 else None))

    return report
