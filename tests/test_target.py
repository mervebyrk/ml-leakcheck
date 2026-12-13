import numpy as np
import pandas as pd

from ml_leakcheck import Status, check_target_leakage, univariate_scores


def test_clean_classification_pass(clean_split):
    train, _ = clean_split
    result = check_target_leakage(train, "y", exclude=["customer_id", "ts"])
    assert result.status == Status.PASS
    assert result.metrics["task"] == "classification"
    assert result.details


def test_leaky_feature_fail(leaky_split):
    train, _ = leaky_split
    result = check_target_leakage(train, "y", exclude=["customer_id", "ts"])
    assert result.status == Status.FAIL
    assert result.offending[0] == "leak"
    assert result.metrics["top_feature"] == "leak"


def test_warn_band():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    noisy = np.where(rng.uniform(size=2000) < 0.92, y, 1 - y) + rng.normal(0, 0.01, 2000)
    df = pd.DataFrame({"f": noisy, "y": y})
    result = check_target_leakage(df, "y")
    assert result.status == Status.WARN, result.metrics
    assert result.offending == ["f"]


def test_categorical_leak_and_id_not_flagged():
    rng = np.random.default_rng(1)
    n = 1500
    y = rng.integers(0, 2, n)
    df = pd.DataFrame({
        "status_code": np.where(y == 1, "CLOSED_DEFAULT", "ACTIVE"),
        "row_id": [f"id{i}" for i in range(n)],  # unique strings -> no signal out-of-fold
        "y": y,
    })
    scores, task = univariate_scores(df, "y")
    by_feature = dict(zip(scores["feature"], scores["score"]))
    assert task == "classification"
    assert by_feature["status_code"] > 0.99
    assert by_feature["row_id"] < 0.6


def test_multiclass_target():
    rng = np.random.default_rng(2)
    y = rng.choice(["a", "b", "c"], 900)
    df = pd.DataFrame({"leak": pd.Series(y).map({"a": 0.0, "b": 5.0, "c": 10.0}) +
                       rng.normal(0, 0.1, 900), "noise": rng.normal(size=900), "y": y})
    result = check_target_leakage(df, "y")
    assert result.status == Status.FAIL
    assert result.offending == ["leak"]


def test_regression_target():
    rng = np.random.default_rng(3)
    y = rng.normal(size=1000)
    df = pd.DataFrame({
        "leak": y * 2 + rng.normal(0, 0.05, 1000),
        "nonlinear_leak": np.abs(y) + rng.normal(0, 0.01, 1000),
        "cat": np.where(y > 0, "pos", "neg"),
        "noise": rng.normal(size=1000),
        "const": 1.0,
        "y": y,
    })
    scores, task = univariate_scores(df, "y")
    by_feature = dict(zip(scores["feature"], scores["score"]))
    assert task == "regression"
    assert by_feature["leak"] > 0.99
    assert by_feature["noise"] < 0.3
    assert by_feature["const"] == 0.0
    result = check_target_leakage(df, "y")
    assert result.status == Status.FAIL
    assert "leak" in result.offending
    assert "noise" not in result.offending


def test_skip_when_single_class_or_no_features():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [1, 1, 1]})
    assert check_target_leakage(df, "y").status == Status.SKIP
    df = pd.DataFrame({"y": [0, 1, 0, 1]})
    assert check_target_leakage(df, "y").status == Status.SKIP


def test_datetime_and_bool_features_and_missing_values():
    rng = np.random.default_rng(4)
    n = 600
    y = rng.integers(0, 2, n)
    x = rng.normal(size=n)
    x[::10] = np.nan
    df = pd.DataFrame({
        "when": pd.date_range("2023-01-01", periods=n, freq="h"),
        "flag": rng.integers(0, 2, n).astype(bool),
        "x": x,
        "y": y,
    })
    result = check_target_leakage(df, "y")
    assert result.status == Status.PASS
    assert result.metrics["n_features"] == 3


def test_subsampling_and_explicit_task():
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"x": rng.normal(size=5000), "y": rng.integers(0, 3, 5000)})
    result = check_target_leakage(df, "y", max_rows=1000, task="regression")
    assert result.metrics["task"] == "regression"
