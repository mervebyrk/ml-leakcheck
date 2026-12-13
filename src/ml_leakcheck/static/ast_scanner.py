"""Static (AST) scanner catching leakage-prone code patterns.

Rules
-----
LC001  A preprocessing transformer (scaler, imputer, encoder, feature selector, PCA...)
       is fitted on the full dataset *before* the train/test split or cross-validation.
LC002  A resampler (SMOTE, ADASYN, RandomOverSampler...) is applied before the split.
LC003  Missing values are filled with a global statistic (``df.fillna(df.mean())``)
       before the split.
LC004  A transformer or model is fitted on test data (``scaler.fit(X_test)``).

Add ``# leakcheck: ignore`` (or ``# noqa: LC001``) at the end of a line to silence it.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from ml_leakcheck.core.report import CheckResult, LeakageReport, Status

# --------------------------------------------------------------------------- catalogue
_SCALERS = {
    "StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler", "Normalizer",
    "QuantileTransformer", "PowerTransformer", "KBinsDiscretizer", "SplineTransformer",
}
_IMPUTERS = {"SimpleImputer", "KNNImputer", "IterativeImputer", "MissingIndicator"}
_ENCODERS = {
    "TargetEncoder", "MEstimateEncoder", "LeaveOneOutEncoder", "CatBoostEncoder",
    "JamesSteinEncoder", "WOEEncoder", "GLMMEncoder", "QuantileEncoder", "SummaryEncoder",
    "CountEncoder", "OrdinalEncoder", "OneHotEncoder",
}
_SELECTORS = {
    "SelectKBest", "SelectPercentile", "SelectFromModel", "RFE", "RFECV", "SelectFpr",
    "SelectFdr", "SelectFwe", "GenericUnivariateSelect", "SequentialFeatureSelector",
    "VarianceThreshold",
}
_DECOMPOSITION = {
    "PCA", "IncrementalPCA", "KernelPCA", "TruncatedSVD", "FactorAnalysis", "FastICA",
    "NMF", "LinearDiscriminantAnalysis", "TSNE", "UMAP",
}
_COMPOSITES = {"Pipeline", "make_pipeline", "ColumnTransformer", "make_column_transformer",
               "FeatureUnion", "make_union"}
RESAMPLERS = {
    "SMOTE", "ADASYN", "BorderlineSMOTE", "SVMSMOTE", "KMeansSMOTE", "SMOTENC", "SMOTEN",
    "RandomOverSampler", "RandomUnderSampler", "NearMiss", "TomekLinks",
    "EditedNearestNeighbours", "ClusterCentroids", "SMOTETomek", "SMOTEENN",
}
LEAKY_TRANSFORMERS = _SCALERS | _IMPUTERS | _ENCODERS | _SELECTORS | _DECOMPOSITION

SPLIT_FUNCTIONS = {
    "train_test_split", "cross_val_score", "cross_validate", "cross_val_predict",
    "learning_curve", "validation_curve", "permutation_test_score",
}
SPLITTER_CLASSES = {
    "KFold", "StratifiedKFold", "GroupKFold", "StratifiedGroupKFold", "TimeSeriesSplit",
    "ShuffleSplit", "StratifiedShuffleSplit", "GroupShuffleSplit", "RepeatedKFold",
    "RepeatedStratifiedKFold", "LeaveOneOut", "LeavePOut", "LeaveOneGroupOut",
    "LeavePGroupsOut", "PredefinedSplit",
}
SEARCH_CLASSES = {"GridSearchCV", "RandomizedSearchCV", "HalvingGridSearchCV",
                  "HalvingRandomSearchCV"}
FIT_METHODS = {"fit", "fit_transform", "fit_resample", "partial_fit"}
GLOBAL_STATS = {"mean", "median", "mode", "std", "var", "min", "max", "quantile"}

RULES = {
    "LC001": "Transformer fitted on the full dataset before the train/test split",
    "LC002": "Resampling applied before the train/test split",
    "LC003": "Missing values filled with a global statistic before the split",
    "LC004": "Transformer or model fitted on test data",
}
_SUGGESTIONS = {
    "LC001": "Split first, then fit on the training data only (`fit` on X_train, `transform` "
             "on X_test) — or wrap the transformer in a `Pipeline` evaluated by CV.",
    "LC002": "Resample only the training split (use `imblearn.pipeline.Pipeline` inside CV).",
    "LC003": "Compute the statistic on the training split only (e.g. `SimpleImputer` fitted on "
             "X_train) and reuse it for the test split.",
    "LC004": "Never call `fit` on test data; fit on train and only `transform`/`predict` on test.",
}
_SEVERITY = {"LC001": Status.FAIL, "LC002": Status.FAIL, "LC003": Status.WARN,
             "LC004": Status.FAIL}
_IGNORE_RE = re.compile(r"#\s*(leakcheck:\s*ignore|noqa(?::\s*(?P<codes>[A-Z0-9, ]+))?)", re.I)


@dataclass
class CodeFinding:
    path: str
    line: int
    col: int
    rule: str
    message: str
    code: str = ""
    cell: Optional[int] = None

    @property
    def severity(self) -> Status:
        return _SEVERITY[self.rule]

    @property
    def suggestion(self) -> str:
        return _SUGGESTIONS[self.rule]

    @property
    def location(self) -> str:
        if self.cell is not None:
            return f"{self.path} [cell {self.cell}]:{self.line}"
        return f"{self.path}:{self.line}"

    def to_dict(self) -> Dict[str, object]:
        return {"location": self.location, "line": self.line, "rule": self.rule,
                "severity": self.severity.value, "message": self.message, "code": self.code}


# --------------------------------------------------------------------------- helpers
def _tokens(name: str) -> List[str]:
    # split snake_case, camelCase and dotted names into lowercase tokens
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [t for t in re.split(r"[^a-zA-Z0-9]+", name.lower()) if t]


def _refers_to(node: ast.AST, kind: str) -> bool:
    """Does an expression mention an identifier looking like a train/test split?"""
    for sub in ast.walk(node):
        ident = None
        if isinstance(sub, ast.Name):
            ident = sub.id
        elif isinstance(sub, ast.Attribute):
            ident = sub.attr
        if not ident:
            continue
        for tok in _tokens(ident):
            if kind == "train" and (tok.startswith("train") or tok in {"xtrain", "ytrain",
                                                                       "dftrain", "trn"}):
                return True
            if kind == "test" and (tok.startswith("test") or tok in {"xtest", "ytest",
                                                                     "dftest", "holdout"}):
                return True
    return False


def _dotted(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


Position = Tuple[int, int]


@dataclass
class _Event:
    pos: Position
    kind: str  # "split" | "fit" | "fillna"
    node: ast.AST
    rule: str = ""
    label: str = ""


class _Scanner(ast.NodeVisitor):
    def __init__(self) -> None:
        self.aliases: Dict[str, str] = {}
        self.instances: Dict[str, str] = {}  # variable -> class name (or composite marker)
        self.scopes: List[List[_Event]] = [[]]
        self.finished: List[List[_Event]] = []

    # -- name resolution ------------------------------------------------------
    def _class_of_call(self, call: ast.AST) -> Optional[str]:
        if not isinstance(call, ast.Call):
            return None
        func = call.func
        if isinstance(func, ast.Name):
            name = self.aliases.get(func.id, func.id)
        elif isinstance(func, ast.Attribute):
            name = func.attr
        else:
            return None
        if name in _COMPOSITES:
            inner = [self._class_of_call(n) for n in ast.walk(call) if n is not call]
            leaky = [c for c in inner if c in LEAKY_TRANSFORMERS or c in RESAMPLERS]
            return f"{name}({leaky[0]})" if leaky else name
        return name

    def _receiver_class(self, node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Call):
            return self._class_of_call(node)
        dotted = _dotted(node)
        return self.instances.get(dotted) if dotted else None

    @staticmethod
    def _base_class(cls: Optional[str]) -> Optional[str]:
        if cls and "(" in cls:
            return cls[cls.index("(") + 1:-1]
        return cls

    # -- imports ----------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.asname:
                self.aliases[alias.asname] = alias.name.split(".")[-1]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.asname:
                self.aliases[alias.asname] = alias.name

    # -- scopes -----------------------------------------------------------------
    def _visit_scope(self, node: ast.AST) -> None:
        self.scopes.append([])
        self.generic_visit(node)
        self.finished.append(self.scopes.pop())

    visit_FunctionDef = _visit_scope
    visit_AsyncFunctionDef = _visit_scope

    def finish(self) -> List[List[_Event]]:
        return self.finished + [self.scopes[0]]

    def _emit(self, event: _Event) -> None:
        self.scopes[-1].append(event)

    # -- assignments ------------------------------------------------------------
    def _record_assignment(self, targets: Sequence[ast.AST], value: Optional[ast.AST]) -> None:
        cls = self._class_of_call(value) if value is not None else None
        for target in targets:
            dotted = _dotted(target)
            if dotted is None:
                continue
            if cls:
                self.instances[dotted] = cls
            else:
                self.instances.pop(dotted, None)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        self._record_assignment(node.targets, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        self._record_assignment([node.target], node.value)

    # -- calls ------------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)  # children first: nested calls execute before this one
        func = node.func
        start = (node.lineno, node.col_offset)
        end = (getattr(node, "end_lineno", node.lineno), getattr(node, "end_col_offset", 0))

        if isinstance(func, ast.Name) and self.aliases.get(func.id, func.id) in SPLIT_FUNCTIONS:
            self._emit(_Event(end, "split", node, label=func.id))
            return
        if isinstance(func, ast.Attribute) and func.attr in SPLIT_FUNCTIONS:
            self._emit(_Event(end, "split", node, label=func.attr))
            return
        if not isinstance(func, ast.Attribute):
            return

        method = func.attr
        receiver_cls = self._receiver_class(func.value)
        base_cls = self._base_class(receiver_cls)

        if method == "split" and base_cls in SPLITTER_CLASSES:
            self._emit(_Event(end, "split", node, label=f"{base_cls}.split"))
            return
        if method == "fit" and base_cls in SEARCH_CLASSES:
            self._emit(_Event(end, "split", node, label=f"{base_cls}.fit"))
            return

        if method in FIT_METHODS and node.args:
            data_arg = node.args[0]
            if _refers_to(data_arg, "test"):
                label = receiver_cls or _dotted(func.value) or "estimator"
                self._emit(_Event(start, "fit", node, rule="LC004",
                                  label=f"`{label}.{method}()` is called on test data"))
                return
            if _refers_to(data_arg, "train"):
                return
            if base_cls in RESAMPLERS:
                self._emit(_Event(start, "fit", node, rule="LC002",
                                  label=f"`{base_cls}.{method}()` resamples the full dataset"))
            elif base_cls in LEAKY_TRANSFORMERS:
                shown = receiver_cls if receiver_cls != base_cls else base_cls
                self._emit(_Event(start, "fit", node, rule="LC001",
                                  label=f"`{shown}.{method}()` learns statistics from the full "
                                        "dataset"))
            return

        if method == "fillna" and node.args and not _refers_to(func.value, "train"):
            stat = node.args[0]
            if isinstance(stat, ast.Subscript):
                stat = stat.value
            if (isinstance(stat, ast.Call) and isinstance(stat.func, ast.Attribute)
                    and stat.func.attr in GLOBAL_STATS
                    and not _refers_to(stat.func.value, "train")):
                self._emit(_Event(start, "fillna", node, rule="LC003",
                                  label=f"`fillna(...{stat.func.attr}())` uses a statistic "
                                        "computed on the full dataset"))


# --------------------------------------------------------------------------- public API
def _ignored(line: str, rule: str) -> bool:
    match = _IGNORE_RE.search(line)
    if not match:
        return False
    if match.group(1).lower().startswith("leakcheck"):
        return True
    codes = match.group("codes")
    return codes is None or rule in {c.strip().upper() for c in codes.split(",")}


def scan_source(source: str, path: str = "<string>") -> List[CodeFinding]:
    """Scan Python source code and return the list of :class:`CodeFinding`.

    Raises ``SyntaxError`` if the code cannot be parsed.
    """
    tree = ast.parse(source, filename=path)
    scanner = _Scanner()
    scanner.visit(tree)
    lines = source.splitlines()
    findings: List[CodeFinding] = []
    for events in scanner.finish():
        splits = [e.pos for e in events if e.kind == "split"]
        first_split = min(splits) if splits else None
        for event in events:
            if event.kind == "split":
                continue
            if event.rule != "LC004":
                if first_split is None or event.pos >= first_split:
                    continue
            line_no = event.node.lineno
            code_line = lines[line_no - 1] if 0 < line_no <= len(lines) else ""
            if _ignored(code_line, event.rule):
                continue
            message = event.label
            if event.rule != "LC004":
                message += f" before the split on line {first_split[0]}"
            findings.append(CodeFinding(path, line_no, event.node.col_offset, event.rule,
                                        message, code_line.strip()))
    findings.sort(key=lambda f: (f.line, f.col))
    return findings


def _notebook_source(path: Path) -> Tuple[str, List[Tuple[int, int]]]:
    """Concatenate notebook code cells. Returns source and a (cell, line) map per line."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    chunks: List[str] = []
    mapping: List[Tuple[int, int]] = []
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    for cell_no, cell in enumerate(code_cells, start=1):
        src = cell.get("source", "")
        text = "".join(src) if isinstance(src, list) else src
        for i, line in enumerate(text.splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith(("%", "!", "?")) or stripped.endswith("?"):
                line = "# " + line  # IPython magics / shell escapes
            chunks.append(line)
            mapping.append((cell_no, i))
        chunks.append("")
        mapping.append((cell_no, 0))
    return "\n".join(chunks), mapping


def scan_file(path: Union[str, Path]) -> List[CodeFinding]:
    """Scan a ``.py`` file or a Jupyter ``.ipynb`` notebook."""
    path = Path(path)
    shown = _display_path(path)
    if path.suffix == ".ipynb":
        source, mapping = _notebook_source(path)
        findings = scan_source(source, shown)
        for f in findings:
            f.cell, f.line = mapping[f.line - 1]
        return findings
    return scan_source(path.read_text(encoding="utf-8"), shown)


_SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", "node_modules", "build", "dist",
              ".tox", ".mypy_cache", ".pytest_cache", "site-packages", ".ipynb_checkpoints"}


def iter_python_files(paths: Iterable[Union[str, Path]]) -> List[Path]:
    files: List[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if (f.suffix in {".py", ".ipynb"} and f.is_file()
                        and not any(part in _SKIP_DIRS for part in f.parts)):
                    files.append(f)
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(f"No such file or directory: {p}")
    return files


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def scan_code(paths: Union[str, Path, Iterable[Union[str, Path]]],
              strict: bool = False) -> LeakageReport:
    """Scan files/directories and return a :class:`LeakageReport` (one result per file)."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    report = LeakageReport(title="ml-leakcheck code scan", strict=strict)
    files = iter_python_files(paths)
    for file in files:
        name = f"code_scan[{_display_path(file)}]"
        try:
            findings = scan_file(file)
        except SyntaxError as exc:
            report.add(CheckResult(name, Status.SKIP,
                                   f"Could not parse file: {exc.msg} (line {exc.lineno})"))
            continue
        if not findings:
            report.add(CheckResult(name, Status.PASS, "No leakage-prone patterns found.",
                                   metrics={"findings": 0}))
            continue
        status = Status.worst(f.severity for f in findings)
        rules = sorted({f.rule for f in findings})
        report.add(CheckResult(
            name, status,
            f"{len(findings)} leakage-prone pattern(s): " + ", ".join(
                f"{r} ({RULES[r]})" for r in rules),
            metrics={"findings": len(findings), "rules": ",".join(rules)},
            offending=[f.location for f in findings],
            suggestion=" ".join(_SUGGESTIONS[r] for r in rules),
            details=[f.to_dict() for f in findings],
        ))
    if not files:
        report.add(CheckResult("code_scan", Status.SKIP, "No Python files found."))
    return report
