"""Internal helpers shared by the data checks."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


def as_list(value: Optional[Iterable[str] | str]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def require_columns(df: pd.DataFrame, columns: Sequence[str], df_name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Column(s) {missing} not found in {df_name} dataframe.")


def select_features(
    train: pd.DataFrame,
    test: Optional[pd.DataFrame] = None,
    features: Optional[Iterable[str]] = None,
    exclude: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return the feature columns to analyse (common to train/test, minus exclusions)."""
    excluded = set(as_list(exclude))
    if features is not None:
        cols = [c for c in as_list(features) if c not in excluded]
        require_columns(train, cols, "train")
        if test is not None:
            require_columns(test, cols, "test")
        return cols
    cols = [c for c in train.columns if c not in excluded]
    if test is not None:
        test_cols = set(test.columns)
        cols = [c for c in cols if c in test_cols]
    return cols


def is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def is_datetime(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def to_numeric_frame(df: pd.DataFrame, reference: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Encode a mixed-type frame into a float matrix usable by sklearn models.

    * numeric / bool columns are cast to float
    * datetimes are converted to int64 nanoseconds
    * everything else is ordinal encoded (codes shared across ``df`` and ``reference``)
    * missing values are replaced by a sentinel below the column minimum
    """
    out = {}
    for col in df.columns:
        s = df[col]
        if is_datetime(s):
            out[col] = datetime_to_seconds(s)
        elif pd.api.types.is_bool_dtype(s) or is_numeric(s):
            out[col] = s.astype(float)
        else:
            categories = s.astype(str)
            if reference is not None and col in reference.columns:
                vocab = pd.Index(
                    pd.unique(pd.concat([reference[col].astype(str), categories]))
                )
            else:
                vocab = pd.Index(pd.unique(categories))
            codes = vocab.get_indexer(categories).astype(float)
            codes[s.isna().to_numpy()] = np.nan
            out[col] = pd.Series(codes, index=s.index)
    frame = pd.DataFrame(out, index=df.index)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    for col in frame.columns:
        if frame[col].isna().any():
            col_min = frame[col].min()
            sentinel = (col_min - 1.0) if pd.notna(col_min) else -1.0
            frame[col] = frame[col].fillna(sentinel)
    return frame


def datetime_to_seconds(series: pd.Series) -> pd.Series:
    """Convert a datetime-like series to float seconds since epoch (NaT -> NaN)."""
    s = pd.to_datetime(series)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return (s - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


def subsample(df: pd.DataFrame, max_rows: Optional[int], random_state: int) -> pd.DataFrame:
    if max_rows is None or len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=random_state)


def is_classification_target(y: pd.Series, max_classes: int = 20) -> bool:
    """Heuristic: treat bool/object/category or low-cardinality integers as classification."""
    y = y.dropna()
    if pd.api.types.is_bool_dtype(y) or not is_numeric(y):
        return True
    n_unique = y.nunique()
    if n_unique <= 2:
        return True
    if pd.api.types.is_integer_dtype(y) and n_unique <= max_classes:
        return True
    if pd.api.types.is_float_dtype(y) and n_unique <= max_classes:
        return bool(np.all(np.mod(y.to_numpy(), 1) == 0))
    return False
