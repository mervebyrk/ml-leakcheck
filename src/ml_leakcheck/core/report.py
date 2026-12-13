"""Result data structures shared by all checks: ``Status``, ``CheckResult``, ``LeakageReport``."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, Iterator, List, Optional


class Status(str, Enum):
    """Outcome of a single leakage check."""

    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"

    @property
    def emoji(self) -> str:
        return {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "SKIP": "⏭️"}[self.value]

    @property
    def severity(self) -> int:
        return {"SKIP": 0, "PASS": 1, "WARN": 2, "FAIL": 3}[self.value]

    @classmethod
    def worst(cls, statuses: Iterable[Status]) -> Status:
        statuses = list(statuses)
        if not statuses:
            return cls.PASS
        return max(statuses, key=lambda s: s.severity)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


@dataclass
class CheckResult:
    """Standardised output of a single check.

    Attributes
    ----------
    name:
        Machine friendly name of the check (e.g. ``"entity_overlap"``).
    status:
        ``PASS``, ``WARN``, ``FAIL`` or ``SKIP``.
    message:
        One-line human readable explanation.
    metrics:
        Numeric metrics backing the decision (ratios, AUCs, counts...).
    offending:
        Columns, ids or code locations responsible for the leakage.
    suggestion:
        Actionable advice on how to fix the problem.
    details:
        Optional list of row-like dictionaries (e.g. per-feature scores,
        per-finding code locations) rendered as a sub-table in reports.
    """

    name: str
    status: Status
    message: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    offending: List[str] = field(default_factory=list)
    suggestion: Optional[str] = None
    details: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status != Status.FAIL

    @property
    def headline_metric(self) -> str:
        """A short ``key=value`` string with the most relevant metric."""
        if not self.metrics:
            return "-"
        key, value = next(iter(self.metrics.items()))
        return f"{key}={_fmt(value)}"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return _jsonable(data)


@dataclass
class LeakageReport:
    """A collection of :class:`CheckResult` objects with convenience helpers."""

    results: List[CheckResult] = field(default_factory=list)
    title: str = "ml-leakcheck report"
    strict: bool = False

    # ------------------------------------------------------------------ basics
    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    def extend(self, results: Iterable[CheckResult]) -> None:
        self.results.extend(results)

    def __iter__(self) -> Iterator[CheckResult]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, name: str) -> CheckResult:
        for result in self.results:
            if result.name == name:
                return result
        raise KeyError(name)

    def __bool__(self) -> bool:
        # A report object is always truthy; use ``.passed`` for the verdict.
        return True

    # ----------------------------------------------------------------- verdict
    @property
    def status(self) -> Status:
        return Status.worst(r.status for r in self.results)

    @property
    def failures(self) -> List[CheckResult]:
        return [r for r in self.results if r.status == Status.FAIL]

    @property
    def warnings(self) -> List[CheckResult]:
        return [r for r in self.results if r.status == Status.WARN]

    @property
    def passed(self) -> bool:
        """``True`` when no check failed (and, in strict mode, none warned)."""
        if self.failures:
            return False
        if self.strict and self.warnings:
            return False
        return True

    def summary(self) -> str:
        counts = {s: 0 for s in Status}
        for r in self.results:
            counts[r.status] += 1
        verdict = "PASSED" if self.passed else "LEAKAGE DETECTED"
        return (
            f"{verdict}: {counts[Status.FAIL]} failed, {counts[Status.WARN]} warnings, "
            f"{counts[Status.PASS]} passed, {counts[Status.SKIP]} skipped"
        )

    # ----------------------------------------------------------------- outputs
    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "passed": self.passed,
            "status": self.status.value,
            "summary": self.summary(),
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def to_markdown(self) -> str:
        from ml_leakcheck.formatters.markdown import render_markdown

        return render_markdown(self)

    def to_text(self) -> str:
        from ml_leakcheck.formatters.terminal import render_text

        return render_text(self)

    def print(self) -> None:  # pragma: no cover - thin wrapper around rich/print
        from ml_leakcheck.formatters.terminal import print_report

        print_report(self)

    def __str__(self) -> str:
        return self.to_text()

    @classmethod
    def merge(cls, reports: Iterable[LeakageReport], title: str = "ml-leakcheck report",
              strict: bool = False) -> LeakageReport:
        merged = cls(title=title, strict=strict)
        for report in reports:
            merged.extend(report.results)
        return merged


# --------------------------------------------------------------------- helpers
def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas scalars into plain Python types."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except (ValueError, TypeError):  # pragma: no cover - arrays
            pass
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
