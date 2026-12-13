"""Terminal output: plain text (no dependency) or a Rich table when ``rich`` is installed."""

from __future__ import annotations

import sys
from typing import List, Optional, TextIO

from ml_leakcheck.core.report import LeakageReport, Status, _fmt

_COLORS = {Status.PASS: "green", Status.WARN: "yellow", Status.FAIL: "red", Status.SKIP: "dim"}


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def render_text(report: LeakageReport, verbose: bool = True) -> str:
    """Render a report as plain, dependency-free text."""
    lines: List[str] = [report.title, "=" * len(report.title)]
    if report.results:
        name_w = min(max(len(r.name) for r in report.results), 48)
        for r in report.results:
            lines.append(f"[{r.status.value:<4}] {_truncate(r.name, 48):<{name_w}}  {r.message}")
            if verbose and r.status in (Status.FAIL, Status.WARN):
                if r.offending:
                    shown = ", ".join(map(str, r.offending[:10]))
                    lines.append(f"{'':7}{'':{name_w}}  -> offending: {shown}")
                for d in r.details:
                    if "location" in d:
                        lines.append(f"{'':7}{'':{name_w}}  -> {d['location']} {d['rule']}: "
                                     f"{d['code']}")
                if r.suggestion:
                    lines.append(f"{'':7}{'':{name_w}}  -> fix: {r.suggestion}")
    else:
        lines.append("No checks were run.")
    lines.append("")
    lines.append(report.summary())
    return "\n".join(lines)


def print_report(report: LeakageReport, file: Optional[TextIO] = None,
                 force_plain: bool = False) -> None:
    """Pretty-print a report, using Rich when available."""
    file = file or sys.stdout
    if not force_plain:
        try:
            _print_rich(report, file)
            return
        except ImportError:
            pass
    print(render_text(report), file=file)


def _print_rich(report: LeakageReport, file: TextIO) -> None:  # pragma: no cover - optional dep
    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    console = Console(file=file)
    table = Table(title=report.title)
    table.add_column("Status", justify="center")
    table.add_column("Check", style="bold")
    table.add_column("Metric")
    table.add_column("Summary", overflow="fold")
    for r in report.results:
        color = _COLORS[r.status]
        metric = ", ".join(f"{k}={_fmt(v)}" for k, v in list(r.metrics.items())[:2]) or "-"
        table.add_row(f"[{color}]{r.status.emoji} {r.status.value}[/{color}]", escape(r.name),
                      escape(metric), escape(r.message))
    console.print(table)
    for r in report.failures + report.warnings:
        for d in r.details:
            if "location" in d:
                console.print(f"  [dim]{escape(d['location'])}[/] {d['rule']}: "
                              f"{escape(d['code'])}")
        if r.suggestion:
            console.print(f"[{_COLORS[r.status]}]{escape(r.name)}[/]: 💡 {escape(r.suggestion)}")
    color = "green" if report.passed else "red"
    console.print(f"[bold {color}]{report.summary()}[/]")
