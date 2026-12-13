"""pytest integration.

Installed automatically through the ``pytest11`` entry point. Provides:

* :func:`assert_no_leakage` / :func:`assert_no_code_leakage` assertion helpers
* the ``leakcheck`` fixture, which records every report produced during a test session
* ``--leakcheck-report=PATH``: write all recorded reports as one Markdown file
  (perfect for ``$GITHUB_STEP_SUMMARY`` or a PR comment)
* ``--leakcheck-strict``: treat warnings as failures

Heavy dependencies (``pandas``, ``scikit-learn``) are imported lazily inside the helpers
so loading this plugin does not slow down unrelated pytest runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Union

import pytest

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

    from ml_leakcheck.core.report import LeakageReport

PathLike = Union[str, Path]


class LeakageError(AssertionError):
    """Raised by the assertion helpers; carries the full report."""

    def __init__(self, report: LeakageReport):
        self.report = report
        super().__init__(f"{report.summary()}\n\n{report.to_markdown()}")


def assert_no_leakage(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    strict: bool = False,
    **kwargs: Any,
) -> LeakageReport:
    """Run :func:`check_leakage` and raise :class:`LeakageError` if leakage is found.

    Returns the report on success so it can be inspected further.
    """
    from ml_leakcheck.core.runner import check_leakage

    report = check_leakage(train, test, strict=strict, **kwargs)
    if not report.passed:
        raise LeakageError(report)
    return report


def assert_no_code_leakage(
    paths: Union[PathLike, Iterable[PathLike]],
    *,
    strict: bool = False,
) -> LeakageReport:
    """Statically scan files/dirs and raise :class:`LeakageError` on leakage-prone code."""
    from ml_leakcheck.static.ast_scanner import scan_code

    report = scan_code(paths, strict=strict)
    if not report.passed:
        raise LeakageError(report)
    return report


class LeakCheck:
    """Helper exposed by the ``leakcheck`` fixture."""

    def __init__(
        self,
        strict: bool = False,
        recorder: Optional[List[LeakageReport]] = None,
        test_id: str = "",
    ):
        self.strict = strict
        self.reports: List[LeakageReport] = recorder if recorder is not None else []
        self.test_id = test_id

    def _record(self, report: LeakageReport) -> LeakageReport:
        if self.test_id:
            report.title = f"{report.title} — {self.test_id}"
        self.reports.append(report)
        return report

    def check(self, train: pd.DataFrame, test: pd.DataFrame, **kwargs: Any) -> LeakageReport:
        from ml_leakcheck.core.runner import check_leakage

        kwargs.setdefault("strict", self.strict)
        return self._record(check_leakage(train, test, **kwargs))

    def scan(self, paths: Union[PathLike, Iterable[PathLike]]) -> LeakageReport:
        from ml_leakcheck.static.ast_scanner import scan_code

        return self._record(scan_code(paths, strict=self.strict))

    def assert_clean(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        **kwargs: Any,
    ) -> LeakageReport:
        report = self.check(train, test, **kwargs)
        if not report.passed:
            raise LeakageError(report)
        return report

    def assert_clean_code(self, paths: Union[PathLike, Iterable[PathLike]]) -> LeakageReport:
        report = self.scan(paths)
        if not report.passed:
            raise LeakageError(report)
        return report


# ------------------------------------------------------------------- pytest hooks
_REPORTS_KEY = "_ml_leakcheck_reports"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("ml-leakcheck", "data leakage checks")
    group.addoption(
        "--leakcheck-report",
        action="store",
        default=None,
        metavar="PATH",
        help="Write a Markdown summary of all leakcheck reports to PATH.",
    )
    group.addoption(
        "--leakcheck-strict",
        action="store_true",
        default=False,
        help="Treat leakage warnings as failures.",
    )


def pytest_configure(config: pytest.Config) -> None:
    setattr(config, _REPORTS_KEY, [])
    config.addinivalue_line("markers", "leakcheck: data leakage tests (ml-leakcheck)")


@pytest.fixture
def leakcheck(request: pytest.FixtureRequest) -> LeakCheck:
    """Fixture returning a :class:`LeakCheck` helper bound to the session recorder."""
    config = request.config
    recorder = getattr(config, _REPORTS_KEY, None)
    if recorder is None:  # pragma: no cover - plugin loaded without configure
        recorder = []
        setattr(config, _REPORTS_KEY, recorder)
    return LeakCheck(
        strict=bool(config.getoption("--leakcheck-strict")),
        recorder=recorder,
        test_id=request.node.nodeid,
    )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    config = session.config
    path = config.getoption("--leakcheck-report")
    reports: List[LeakageReport] = getattr(config, _REPORTS_KEY, [])
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if reports:
        body = "\n---\n\n".join(r.to_markdown() for r in reports)
    else:
        body = "<!-- ml-leakcheck-report -->\n## ml-leakcheck\n\n_No leakage checks recorded._\n"
    out.write_text(body, encoding="utf-8")


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    reports: List[LeakageReport] = getattr(config, _REPORTS_KEY, [])
    if not reports:
        return
    terminalreporter.section("ml-leakcheck")
    for report in reports:
        terminalreporter.write_line(f"{report.title}: {report.summary()}")
