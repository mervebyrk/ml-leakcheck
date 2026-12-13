"""Target leakage: features that predict the target suspiciously well on their own."""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml_leakcheck._utils import (
    is_classification_target,
    is_datetime,
    is_numeric,
    require_columns,
    select_features,
    subsample,
    to_numeric_frame,
)
from ml_leakcheck.core.report import CheckResult, Status


def _safe_auc(y: np.ndarray, scores: np.ndarray, n_classes: int) -> float:
    try:
        if n_classes == 2:
            auc = roc_auc_score(y, scores if scores.ndim == 1 else scores[:, 1])
            return float(max(auc, 1.0 - auc))
        return float(roc_auc_score(y, scores, multi_class="ovr", labels=list(range(n_classes))))
    except ValueError:
        return float("nan")


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    pearson = abs(np.corrcoef(a, b)[0, 1])
    spearman = abs(pd.Series(a).corr(pd.Series(b), method="spearman"))
    return float(np.nanmax([pearson, spearman]))


def _oof_category_proba(x: np.ndarray, y: np.ndarray, n_classes: int, folds) -> np.ndarray:
    """Out-of-fold smoothed class frequencies per category (target encoding without leakage)."""
    proba = np.zeros((len(x), n_classes))
    for tr, va in folds:
        prior = np.bincount(y[tr], minlength=n_classes) / len(tr)
        counts = pd.crosstab(pd.Series(x[tr], name="x"), pd.Series(y[tr], name="y"))
        counts = counts.reindex(columns=range(n_classes), fill_value=0)
        totals = counts.sum(axis=1).to_numpy()[:, None]
        probs = (counts.to_numpy() + prior) / (totals + 1.0)
        table = pd.DataFrame(probs, index=counts.index)
        mapped = table.reindex(pd.Index(x[va])).to_numpy(copy=True)
        missing = np.isnan(mapped).any(axis=1)
        mapped[missing] = prior
        proba[va] = mapped
    return proba


def _oof_category_mean(x: np.ndarray, y: np.ndarray, folds) -> np.ndarray:
    pred = np.zeros(len(x))
    for tr, va in folds:
        means = pd.Series(y[tr]).groupby(pd.Series(x[tr])).mean()
        mapped = pd.Series(x[va]).map(means).to_numpy(dtype=float, copy=True)
        mapped[np.isnan(mapped)] = y[tr].mean()
        pred[va] = mapped
    return pred


def _tree_oof(x: np.ndarray, y: np.ndarray, classification: bool, n_classes: int, folds,
              random_state: int) -> np.ndarray:
    X = x.reshape(-1, 1)
    min_leaf = max(5, len(x) // 500)
    out = np.zeros((len(x), n_classes)) if classification else np.zeros(len(x))
    for tr, va in folds:
        if classification:
            model = DecisionTreeClassifier(max_depth=4, min_samples_leaf=min_leaf,
                                           random_state=random_state)
            model.fit(X[tr], y[tr])
            proba = np.zeros((len(va), n_classes))
            proba[:, model.classes_] = model.predict_proba(X[va])
            out[va] = proba
        else:
            model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=min_leaf,
                                          random_state=random_state)
            model.fit(X[tr], y[tr])
            out[va] = model.predict(X[va])
    return out


def univariate_scores(
    df: pd.DataFrame,
    target: str,
    features: Optional[Iterable[str]] = None,
    exclude: Optional[Iterable[str]] = None,
    task: str = "auto",
    max_rows: Optional[int] = 20_000,
    n_splits: int = 3,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, str]:
    """Compute a single-feature predictive score for every feature.

    Returns a dataframe with columns ``feature``, ``score`` and ``method`` sorted by
    score (descending) plus the resolved task (``"classification"`` / ``"regression"``).

    * classification -> out-of-fold univariate ROC AUC (binary) / macro OvR AUC (multiclass)
    * regression     -> max(|Pearson|, |Spearman|, sqrt(out-of-fold tree R²))
    """
    require_columns(df, [target], "train")
    data = df[df[target].notna()]
    data = subsample(data, max_rows, random_state)
    cols = [c for c in select_features(data, None, features, list(exclude or []) + [target])]

    y_raw = data[target]
    if task == "auto":
        task = "classification" if is_classification_target(y_raw) else "regression"
    classification = task == "classification"
    if classification:
        y, uniques = pd.factorize(y_raw, sort=True)
        n_classes = len(uniques)
        min_class = int(np.bincount(y).min()) if n_classes else 0
        k = min(n_splits, min_class)
        folds = (list(StratifiedKFold(k, shuffle=True, random_state=random_state).split(y, y))
                 if k >= 2 else [])
    else:
        y = y_raw.astype(float).to_numpy()
        n_classes = 0
        k = min(n_splits, len(y))
        folds = list(KFold(k, shuffle=True, random_state=random_state).split(y)) if k >= 2 else []

    rows: List[Dict[str, object]] = []
    if classification and n_classes < 2:
        return pd.DataFrame(columns=["feature", "score", "method"]), task

    encoded = to_numeric_frame(data[cols]) if cols else pd.DataFrame(index=data.index)
    for col in cols:
        s = data[col]
        x_num = encoded[col].to_numpy(dtype=float)
        categorical = not (is_numeric(s) or is_datetime(s) or pd.api.types.is_bool_dtype(s))
        scores: List[float] = []
        method = "auc" if classification else "corr"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if np.unique(x_num).size <= 1:
                rows.append({"feature": col, "score": 0.5 if classification else 0.0,
                             "method": method})
                continue
            if categorical:
                x_cat = s.astype(str).to_numpy()
                if folds:
                    if classification:
                        proba = _oof_category_proba(x_cat, y, n_classes, folds)
                        scores.append(_safe_auc(y, proba, n_classes))
                    else:
                        scores.append(_abs_corr(_oof_category_mean(x_cat, y, folds), y))
            else:
                if classification and n_classes == 2:
                    scores.append(_safe_auc(y, x_num, 2))
                elif not classification:
                    scores.append(_abs_corr(x_num, y))
                if folds:
                    oof = _tree_oof(x_num, y, classification, n_classes, folds, random_state)
                    if classification:
                        scores.append(_safe_auc(y, oof, n_classes))
                    else:
                        r2 = r2_score(y, oof)
                        scores.append(float(np.sqrt(max(r2, 0.0))))
        valid = [v for v in scores if not np.isnan(v)]
        default = 0.5 if classification else 0.0
        rows.append({"feature": col, "score": round(max(valid), 6) if valid else default,
                     "method": method})

    result = pd.DataFrame(rows, columns=["feature", "score", "method"])
    result = result.sort_values("score", ascending=False, kind="mergesort").reset_index(drop=True)
    return result, task


def check_target_leakage(
    train: pd.DataFrame,
    target: str,
    features: Optional[Iterable[str]] = None,
    exclude: Optional[Iterable[str]] = None,
    auc_threshold: float = 0.95,
    warn_auc_threshold: float = 0.90,
    corr_threshold: float = 0.95,
    warn_corr_threshold: float = 0.90,
    task: str = "auto",
    max_rows: Optional[int] = 20_000,
    random_state: int = 42,
    top_n: int = 10,
) -> CheckResult:
    """Flag features whose stand-alone predictive power is suspiciously high.

    A single feature reaching AUC ≥ ``auc_threshold`` (classification) or correlation ≥
    ``corr_threshold`` (regression) usually means it was computed *from* the target or
    with information only available after the prediction time.
    """
    name = "target_leakage"
    scores, task = univariate_scores(
        train, target, features=features, exclude=exclude, task=task,
        max_rows=max_rows, random_state=random_state,
    )
    if scores.empty:
        return CheckResult(name, Status.SKIP,
                           "Not enough features or target classes to assess target leakage.")
    if task == "classification":
        fail_t, warn_t, metric = auc_threshold, warn_auc_threshold, "auc"
    else:
        fail_t, warn_t, metric = corr_threshold, warn_corr_threshold, "corr"

    failing = scores[scores["score"] >= fail_t]
    warning = scores[(scores["score"] >= warn_t) & (scores["score"] < fail_t)]
    details = [
        {"feature": r.feature, metric: r.score,
         "status": (Status.FAIL if r.score >= fail_t else
                    Status.WARN if r.score >= warn_t else Status.PASS).value}
        for r in scores.head(top_n).itertuples()
    ]
    top = scores.iloc[0]
    metrics = {f"max_{metric}": float(top["score"]), "top_feature": top["feature"],
               "task": task, "n_features": len(scores)}

    if not failing.empty:
        status = Status.FAIL
        offenders = failing["feature"].tolist()
        message = (f"{len(offenders)} feature(s) predict '{target}' almost perfectly on their own "
                   f"({metric} ≥ {fail_t}): {', '.join(map(str, offenders[:5]))}")
        offenders += warning["feature"].tolist()
    elif not warning.empty:
        status = Status.WARN
        offenders = warning["feature"].tolist()
        message = (f"{len(offenders)} feature(s) are highly predictive of '{target}' "
                   f"({metric} ≥ {warn_t}): {', '.join(map(str, offenders[:5]))}")
    else:
        return CheckResult(name, Status.PASS,
                           f"No single feature is suspiciously predictive of '{target}'.",
                           metrics=metrics, details=details)
    return CheckResult(
        name, status, message, metrics=metrics, offending=[str(o) for o in offenders],
        details=details,
        suggestion="Verify these features are available at prediction time and are not derived "
        "from the target (post-event fields, target-encoded columns fit on all data, IDs "
        "correlated with labels). Drop or recompute them inside the CV loop.",
    )
