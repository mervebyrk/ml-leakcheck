"""Command line interface: ``ml-leakcheck check-data`` and ``ml-leakcheck scan-code``.

Exit codes: ``0`` no leakage, ``1`` leakage detected, ``2`` usage / input error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

from ml_leakcheck import __version__
from ml_leakcheck.core.report import LeakageReport
from ml_leakcheck.core.runner import AVAILABLE_CHECKS, check_leakage
from ml_leakcheck.static.ast_scanner import RULES, scan_code

_READERS = {
    ".csv": pd.read_csv,
    ".tsv": lambda p: pd.read_csv(p, sep="\t"),
    ".txt": pd.read_csv,
    ".parquet": pd.read_parquet,
    ".pq": pd.read_parquet,
    ".feather": pd.read_feather,
    ".json": pd.read_json,
    ".jsonl": lambda p: pd.read_json(p, lines=True),
    ".pkl": pd.read_pickle,
    ".pickle": pd.read_pickle,
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
}


def load_table(path: str) -> pd.DataFrame:
    """Load a dataframe from csv / tsv / parquet / feather / json(l) / pickle / excel."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffixes = [s.lower() for s in p.suffixes]
    if suffixes and suffixes[-1] in {".gz", ".bz2", ".zip", ".xz"} and len(suffixes) > 1:
        suffix = suffixes[-2]
    else:
        suffix = suffixes[-1] if suffixes else ""
    reader = _READERS.get(suffix)
    if reader is None:
        raise ValueError(f"Unsupported file type '{suffix}' for {path}. "
                         f"Supported: {', '.join(sorted(_READERS))}")
    return reader(str(p))


def _emit(report: LeakageReport, fmt: str, output: Optional[str]) -> None:
    if fmt == "markdown":
        text = report.to_markdown()
    elif fmt == "json":
        text = report.to_json()
    else:
        text = None
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text if text is not None else report.to_text() + "\n",
                                encoding="utf-8")
        print(report.summary(), file=sys.stderr)
    elif text is not None:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    else:
        from ml_leakcheck.formatters.terminal import print_report

        print_report(report, force_plain=(fmt == "plain"))


def _exit_code(report: LeakageReport, fail_on: str) -> int:
    if fail_on == "never":
        return 0
    if report.failures:
        return 1
    if fail_on == "warn" and report.warnings:
        return 1
    return 0


def _add_output_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--format", "-f", choices=["text", "plain", "markdown", "json"],
                   default="text", help="Output format (default: text, uses rich if installed).")
    p.add_argument("--output", "-o", help="Write the report to this file instead of stdout.")
    p.add_argument("--fail-on", choices=["fail", "warn", "never"], default="fail",
                   help="Exit with code 1 on FAIL (default), on WARN too, or never.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ml-leakcheck",
        description="Detect data leakage in ML datasets and code.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    data = sub.add_parser("check-data", help="Run dataset-level leakage checks on train/test.")
    data.add_argument("--train", required=True, help="Path to the train table.")
    data.add_argument("--test", required=True, help="Path to the test table.")
    data.add_argument("--target", help="Target column (enables target-leakage check).")
    data.add_argument("--time-col", help="Timestamp column (enables temporal check).")
    data.add_argument("--entity-col", action="append",
                      help="Entity/group id column, repeatable for composite keys.")
    data.add_argument("--checks", nargs="+", choices=AVAILABLE_CHECKS,
                      help="Only run these checks.")
    data.add_argument("--skip", nargs="+", choices=AVAILABLE_CHECKS, help="Skip these checks.")
    data.add_argument("--exclude", nargs="+", help="Columns to ignore entirely.")
    data.add_argument("--adversarial-auc-threshold", type=float, default=0.60)
    data.add_argument("--target-auc-threshold", type=float, default=0.95)
    data.add_argument("--target-corr-threshold", type=float, default=0.95)
    data.add_argument("--min-gap", help="Minimum gap between train end and test start, e.g. 7D.")
    data.add_argument("--max-rows", type=int, default=20_000,
                      help="Row budget for model-based checks (default 20000).")
    data.add_argument("--model", choices=["auto", "lightgbm", "random_forest"], default="auto",
                      help="Adversarial validation model.")
    data.add_argument("--seed", type=int, default=42, help="Random state.")
    _add_output_args(data)

    code = sub.add_parser("scan-code", help="Statically scan Python files / notebooks.")
    code.add_argument("paths", nargs="+", help="Files or directories (.py / .ipynb).")
    _add_output_args(code)

    sub.add_parser("rules", help="List the static analysis rules.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "rules":
            for code, desc in RULES.items():
                print(f"{code}  {desc}")
            return 0
        if args.command == "check-data":
            train = load_table(args.train)
            test = load_table(args.test)
            report = check_leakage(
                train, test, target=args.target, time_col=args.time_col,
                entity_col=args.entity_col, checks=args.checks, skip=args.skip,
                exclude=args.exclude,
                adversarial_auc_threshold=args.adversarial_auc_threshold,
                target_auc_threshold=args.target_auc_threshold,
                target_corr_threshold=args.target_corr_threshold,
                min_gap=args.min_gap, max_rows=args.max_rows,
                adversarial_model=args.model, random_state=args.seed,
                strict=args.fail_on == "warn",
            )
        else:
            report = scan_code(args.paths, strict=args.fail_on == "warn")
    except (FileNotFoundError, ValueError, KeyError, ImportError) as exc:
        print(f"ml-leakcheck: error: {exc}", file=sys.stderr)
        return 2

    _emit(report, args.format, args.output)
    return _exit_code(report, args.fail_on)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__: List[str] = ["build_parser", "load_table", "main"]
