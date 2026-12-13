"""Core data structures and the orchestration engine."""

from ml_leakcheck.core.report import CheckResult, LeakageReport, Status

__all__ = ["AVAILABLE_CHECKS", "CheckResult", "LeakageReport", "Status", "check_leakage"]


def __getattr__(name: str):  # lazy import avoids a circular dependency with ``checks``
    if name in {"check_leakage", "AVAILABLE_CHECKS"}:
        from ml_leakcheck.core import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
