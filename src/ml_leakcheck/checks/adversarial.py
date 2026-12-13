"""Adversarial validation: can a model tell train rows from test rows?"""

from __future__ import annotations

import warnings
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ml_leakcheck._utils import select_features, subsample, to_numeric_frame
from ml_leakcheck.core.report import CheckResult, Status


def _make_model(model: str, random_state: int):
    if model in ("auto", "lightgbm"):
        try:
            import lightgbm as lgb

            return lgb.LGBMClassifier(
                n_estimators=200, learning_rate=0.05, num_leaves=31, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, random_state=random_state,
                verbose=-1, n_jobs=-1,
            ), "lightgbm"
        except ImportError:
            if model == "lightgbm":
                raise ImportError(
                    "lightgbm is not installed. `pip install ml-leakcheck[lightgbm]`."
                ) from None
    if model not in ("auto", "lightgbm", "random_forest"):
        raise ValueError(f"Unknown model '{model}'. Use 'auto', 'lightgbm' or 'random_forest'.")
    return RandomForestClassifier(
        n_estimators=150, max_depth=10, min_samples_leaf=3, max_features="sqrt",
        n_jobs=-1, random_state=random_state,
    ), "random_forest"


def check_adversarial(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: Optional[Iterable[str]] = None,
    exclude: Optional[Iterable[str]] = None,
    auc_threshold: float = 0.60,
    top_n: int = 5,
    max_rows: Optional[int] = 20_000,
    n_splits: int = 5,
    model: str = "auto",
    random_state: int = 42,
    group_col: Optional[str] = None,
) -> CheckResult:
    """Train a classifier to distinguish train rows from test rows.

    If the cross-validated ROC AUC exceeds ``auc_threshold`` the two splits are not drawn
    from the same distribution: some feature encodes *which split a row belongs to*
    (row ids, timestamps, post-split transformations, drift...). The ``top_n`` features
    with the highest importance are reported as likely culprits.

    For speed and determinism at most ``max_rows`` rows (split evenly) are used and the
    model is seeded with ``random_state``.

    When ``group_col`` (e.g. ``customer_id``) is given, cross-validation folds are grouped
    by it so that repeated rows of the same entity cannot be memorised across folds — this
    avoids false alarms when one split contains several rows per entity.
    """
    name = "adversarial_validation"
    cols = select_features(train, test, features=features, exclude=exclude)
    if not cols:
        return CheckResult(name, Status.SKIP, "No common feature columns to compare.")
    per_split = None if max_rows is None else max(max_rows // 2, 1)
    extra = [group_col] if group_col and group_col not in cols else []
    tr = subsample(train[cols + extra], per_split, random_state)
    te = subsample(test[cols + extra], per_split, random_state)
    if min(len(tr), len(te)) < n_splits:
        return CheckResult(
            name,
            Status.SKIP,
            f"Need at least {n_splits} rows in each split for adversarial validation.",
        )

    combined = pd.concat([tr, te], axis=0, ignore_index=True)
    X = to_numeric_frame(combined[cols])
    y = np.r_[np.zeros(len(tr), dtype=int), np.ones(len(te), dtype=int)]

    estimator, model_name = _make_model(model, random_state)
    oof = np.zeros(len(y))
    importances = np.zeros(X.shape[1])
    if group_col:
        groups = combined[group_col].astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        if n_groups < n_splits:
            return CheckResult(name, Status.SKIP,
                               f"Need at least {n_splits} distinct '{group_col}' values.")
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(cv.split(X, y, groups))
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(cv.split(X, y))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fit_idx, val_idx in splits:
            est = clone(estimator)
            est.fit(X.iloc[fit_idx], y[fit_idx])
            oof[val_idx] = est.predict_proba(X.iloc[val_idx])[:, 1]
            imp = np.asarray(est.feature_importances_, dtype=float)
            importances += imp / imp.sum() if imp.sum() > 0 else imp
    auc = float(roc_auc_score(y, oof))
    importances /= n_splits

    ranking = (pd.DataFrame({"feature": cols, "importance": importances})
               .sort_values("importance", ascending=False, kind="mergesort")
               .reset_index(drop=True))
    top = ranking.head(top_n)
    details = [{"feature": r.feature, "importance": round(float(r.importance), 4)}
               for r in top.itertuples()]
    metrics = {"auc": round(auc, 4), "threshold": auc_threshold, "model": model_name,
               "rows_used": int(len(y))}
    if group_col:
        metrics["grouped_by"] = group_col

    if auc > auc_threshold:
        return CheckResult(
            name, Status.FAIL,
            f"A {model_name} model separates train from test with AUC={auc:.3f} "
            f"(> {auc_threshold}). Top features: {', '.join(map(str, top['feature']))}",
            metrics=metrics, offending=[str(f) for f in top["feature"]], details=details,
            suggestion="Inspect the top features: drop row ids / timestamps, check for "
            "transformations fitted separately on train and test, and confirm both splits "
            "come from the same population.",
        )
    return CheckResult(
        name, Status.PASS,
        f"Train and test are indistinguishable (AUC={auc:.3f} ≤ {auc_threshold}).",
        metrics=metrics, details=details,
    )
