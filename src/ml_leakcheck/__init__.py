"""ml-leakcheck — catch data leakage in ML projects before it reaches production.

Quick start::

    from ml_leakcheck import check_leakage

    report = check_leakage(train_df, test_df, target="is_fraud",
                           time_col="event_timestamp", entity_col="customer_id")
    assert report.passed, report.to_markdown()
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

__version__ = "0.1.0"

_LAZY_IMPORTS: Dict[str, Tuple[str, str]] = {
    "AVAILABLE_CHECKS": ("ml_leakcheck.core.runner", "AVAILABLE_CHECKS"),
    "CheckResult": ("ml_leakcheck.core.report", "CheckResult"),
    "CodeFinding": ("ml_leakcheck.static.ast_scanner", "CodeFinding"),
    "LeakageReport": ("ml_leakcheck.core.report", "LeakageReport"),
    "Status": ("ml_leakcheck.core.report", "Status"),
    "assert_no_code_leakage": ("ml_leakcheck.pytest_plugin", "assert_no_code_leakage"),
    "assert_no_leakage": ("ml_leakcheck.pytest_plugin", "assert_no_leakage"),
    "check_adversarial": ("ml_leakcheck.checks.adversarial", "check_adversarial"),
    "check_duplicates": ("ml_leakcheck.checks.overlap", "check_duplicates"),
    "check_entity_overlap": ("ml_leakcheck.checks.overlap", "check_entity_overlap"),
    "check_leakage": ("ml_leakcheck.core.runner", "check_leakage"),
    "check_target_leakage": ("ml_leakcheck.checks.target", "check_target_leakage"),
    "check_temporal_cutoff": ("ml_leakcheck.checks.temporal", "check_temporal_cutoff"),
    "check_temporal_folds": ("ml_leakcheck.checks.temporal", "check_temporal_folds"),
    "scan_code": ("ml_leakcheck.static.ast_scanner", "scan_code"),
    "scan_file": ("ml_leakcheck.static.ast_scanner", "scan_file"),
    "scan_source": ("ml_leakcheck.static.ast_scanner", "scan_source"),
    "univariate_scores": ("ml_leakcheck.checks.target", "univariate_scores"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:  # pragma: no cover - interactive helper
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


__all__ = ["__version__", *_LAZY_IMPORTS]
