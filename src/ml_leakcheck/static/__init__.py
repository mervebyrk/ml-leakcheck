"""Static code analysis for leakage-prone patterns."""

from ml_leakcheck.static.ast_scanner import (
    RULES,
    CodeFinding,
    iter_python_files,
    scan_code,
    scan_file,
    scan_source,
)

__all__ = ["RULES", "CodeFinding", "iter_python_files", "scan_code", "scan_file", "scan_source"]
