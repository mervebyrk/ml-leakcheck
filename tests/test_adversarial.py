import numpy as np
import pandas as pd
import pytest

from ml_leakcheck import Status, check_adversarial


def test_same_distribution_pass(clean_split):
    train, test = clean_split
    result = check_adversarial(train, test, exclude=["customer_id", "ts", "y"],
                               model="random_forest")
    assert result.status == Status.PASS
    assert result.metrics["auc"] < 0.6
    assert result.metrics["model"] == "random_forest"


def test_shifted_feature_fail_and_ranked_first(clean_split):
    train, test = clean_split
    test = test.copy()
    test["x2"] = test["x2"] + 3.0
    result = check_adversarial(train, test, exclude=["customer_id", "ts", "y"],
                               model="random_forest")
    assert result.status == Status.FAIL
    assert result.offending[0] == "x2"
    assert result.details[0]["feature"] == "x2"


def test_row_id_detected():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"row_id": np.arange(500), "x": rng.normal(size=500)})
    test = pd.DataFrame({"row_id": np.arange(500, 800), "x": rng.normal(size=300)})
    result = check_adversarial(train, test, model="random_forest", top_n=1)
    assert result.status == Status.FAIL
    assert result.offending == ["row_id"]


def test_grouped_cv_avoids_entity_memorisation():
    rng = np.random.default_rng(1)
    # train: 200 customers x 4 rows sharing static attributes; test: new customers, 1 row each
    n_c = 200
    attrs = pd.DataFrame({"cid": [f"c{i}" for i in range(n_c)],
                          "age": rng.integers(20, 70, n_c), "income": rng.normal(50, 10, n_c)})
    train = attrs.loc[attrs.index.repeat(4)].reset_index(drop=True)
    test = pd.DataFrame({"cid": [f"t{i}" for i in range(300)],
                         "age": rng.integers(20, 70, 300), "income": rng.normal(50, 10, 300)})
    ungrouped = check_adversarial(train, test, exclude=["cid"], model="random_forest")
    grouped = check_adversarial(train, test, exclude=["cid"], model="random_forest",
                                group_col="cid")
    assert grouped.metrics["auc"] < ungrouped.metrics["auc"]
    assert grouped.status == Status.PASS
    assert grouped.metrics["grouped_by"] == "cid"


def test_skips():
    small = pd.DataFrame({"x": [1, 2]})
    assert check_adversarial(small, small).status == Status.SKIP
    assert check_adversarial(pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1]})).status == \
        Status.SKIP
    df = pd.DataFrame({"g": ["a"] * 10, "x": range(10)})
    assert check_adversarial(df, df, group_col="g").status == Status.SKIP


def test_unknown_model_raises(clean_split):
    train, test = clean_split
    with pytest.raises(ValueError):
        check_adversarial(train, test, model="xgboost")


def test_lightgbm_missing_raises(monkeypatch, clean_split):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "lightgbm":
            raise ImportError("no lightgbm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    train, test = clean_split
    with pytest.raises(ImportError):
        check_adversarial(train, test, model="lightgbm")
    # "auto" silently falls back to random forest
    result = check_adversarial(train, test, exclude=["customer_id", "ts", "y"], model="auto")
    assert result.metrics["model"] == "random_forest"


def test_deterministic(clean_split):
    train, test = clean_split
    a = check_adversarial(train, test, exclude=["customer_id", "ts"], model="random_forest")
    b = check_adversarial(train, test, exclude=["customer_id", "ts"], model="random_forest")
    assert a.metrics["auc"] == b.metrics["auc"]
