import numpy as np
import pandas as pd
import pytest


def _make_frame(n: int, seed: int, start: str = "2023-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], size=n)
    logit = 0.8 * x1 - 0.5 * x2 + 0.3 * (cat == "a")
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({
        "customer_id": [f"c{seed}_{i}" for i in range(n)],
        "ts": pd.date_range(start, periods=n, freq="h"),
        "x1": x1,
        "x2": x2,
        "cat": cat,
        "y": y,
    })


@pytest.fixture
def clean_split():
    train = _make_frame(600, seed=1, start="2023-01-01")
    test = _make_frame(300, seed=2, start="2023-03-01")
    return train, test


@pytest.fixture
def leaky_split(clean_split):
    train, test = clean_split
    train = train.copy()
    test = test.copy()
    # target copy with a bit of noise
    rng = np.random.default_rng(3)
    train["leak"] = np.where(rng.uniform(size=len(train)) < 0.98, train["y"], 1 - train["y"])
    test["leak"] = test["y"]
    # duplicated rows + shared customers
    test = pd.concat([test, train.head(30)], ignore_index=True)
    return train, test
