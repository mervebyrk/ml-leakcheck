import json
import textwrap

import pytest

from ml_leakcheck import Status, scan_code, scan_file, scan_source


def rules(src: str):
    return [f.rule for f in scan_source(textwrap.dedent(src))]


def test_scaler_before_split_flagged():
    src = """
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    """
    findings = scan_source(textwrap.dedent(src))
    assert [f.rule for f in findings] == ["LC001"]
    assert findings[0].line == 5
    assert "StandardScaler" in findings[0].message
    assert findings[0].severity == Status.FAIL


def test_fit_after_split_on_train_is_clean():
    src = """
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    scaler = StandardScaler().fit(X_train)
    X_test = scaler.transform(X_test)
    """
    assert rules(src) == []


def test_fit_on_train_named_variable_before_split_is_clean():
    src = """
    scaler = MinMaxScaler()
    scaler.fit(train_df[cols])
    a, b = train_test_split(df)
    """
    assert rules(src) == []


def test_no_split_in_scope_means_no_finding():
    assert rules("s = StandardScaler()\nX = s.fit_transform(X)\n") == []


def test_inline_chained_and_nested_in_split_call():
    src = """
    X_tr, X_te = train_test_split(SimpleImputer().fit_transform(X))
    """
    assert rules(src) == ["LC001"]


def test_alias_and_module_attribute_resolution():
    src = """
    import sklearn.preprocessing as skp
    from sklearn.impute import KNNImputer as KI
    from sklearn import model_selection as ms
    imp = KI()
    imp.fit(X)
    Z = skp.RobustScaler().fit_transform(X)
    parts = ms.train_test_split(X, y)
    """
    assert rules(src) == ["LC001", "LC001"]


def test_resampler_before_split():
    src = """
    from imblearn.over_sampling import SMOTE
    X_res, y_res = SMOTE(random_state=0).fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res)
    """
    assert rules(src) == ["LC002"]


def test_fillna_global_stat():
    src = """
    df = df.fillna(df.mean())
    df["a"] = df["a"].fillna(df["a"].mode()[0])
    train, test = train_test_split(df)
    """
    assert rules(src) == ["LC003", "LC003"]
    clean = """
    train, test = train_test_split(df)
    train = train.fillna(train.median())
    test = test.fillna(train.median())
    """
    assert rules(clean) == []


def test_fit_on_test_data_always_flagged():
    src = """
    model.fit(X_test, y_test)
    enc = OneHotEncoder().fit(df_test)
    """
    assert rules(src) == ["LC004", "LC004"]


def test_cross_val_and_splitters_count_as_split():
    src = """
    sel = SelectKBest(k=5)
    X2 = sel.fit_transform(X, y)
    scores = cross_val_score(model, X2, y, cv=5)
    """
    assert rules(src) == ["LC001"]
    src = """
    pca = PCA(5)
    X2 = pca.fit_transform(X)
    kf = KFold(5)
    for tr, va in kf.split(X2):
        pass
    """
    assert rules(src) == ["LC001"]
    src = """
    X2 = StandardScaler().fit_transform(X)
    gs = GridSearchCV(model, grid)
    gs.fit(X2, y)
    """
    assert rules(src) == ["LC001"]


def test_composite_pipeline_fit_before_split():
    src = """
    pre = ColumnTransformer([("num", StandardScaler(), cols)])
    Xp = pre.fit_transform(X)
    a, b = train_test_split(Xp)
    """
    findings = scan_source(textwrap.dedent(src))
    assert [f.rule for f in findings] == ["LC001"]
    assert "ColumnTransformer(StandardScaler)" in findings[0].message


def test_pipeline_in_cross_val_is_clean():
    src = """
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    scores = cross_val_score(pipe, X, y)
    pipe.fit(X, y)
    """
    assert rules(src) == []


def test_function_scopes_are_independent():
    src = """
    def prep(X):
        return StandardScaler().fit_transform(X)

    def evaluate(X, y):
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        return train_test_split(Xs, y)

    async def other(X):
        return train_test_split(X)
    """
    findings = scan_source(textwrap.dedent(src))
    assert [(f.rule, f.line) for f in findings] == [("LC001", 7)]


def test_attribute_instances_and_reassignment():
    src = """
    class Trainer:
        def run(self, X, y):
            self.scaler: StandardScaler = StandardScaler()
            self.scaler.fit(X)
            return train_test_split(X, y)
    s = StandardScaler()
    s = load_model()
    s.fit(X)
    train_test_split(X)
    """
    assert rules(src) == ["LC001"]


def test_ignore_comments():
    src = """
    X = StandardScaler().fit_transform(X)  # leakcheck: ignore
    Y = MinMaxScaler().fit_transform(Y)  # noqa: LC001
    Z = PCA().fit_transform(Z)  # noqa: E501
    W = PCA().fit_transform(W)  # noqa
    train_test_split(X)
    """
    assert rules(src) == ["LC001"]


def test_scan_file_notebook(tmp_path):
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# title"]},
            {"cell_type": "code", "source": ["%matplotlib inline\n", "import pandas as pd\n"]},
            {"cell_type": "code",
             "source": "scaler = StandardScaler()\nX = scaler.fit_transform(X)"},
            {"cell_type": "code", "source": ["!pip install foo\n", "df?\n",
                                              "X_tr, X_te = train_test_split(X)"]},
        ],
        "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
    }
    path = tmp_path / "analysis.ipynb"
    path.write_text(json.dumps(nb))
    findings = scan_file(path)
    assert len(findings) == 1
    assert findings[0].cell == 2 and findings[0].line == 2
    assert "[cell 2]:2" in findings[0].location


def test_scan_code_report_directory(tmp_path):
    (tmp_path / "leaky.py").write_text(
        "X = StandardScaler().fit_transform(X)\nparts = train_test_split(X)\n")
    (tmp_path / "clean.py").write_text("x = 1\n")
    (tmp_path / "broken.py").write_text("def (:\n")
    skipped = tmp_path / ".venv"
    skipped.mkdir()
    (skipped / "lib.py").write_text("X = StandardScaler().fit_transform(X)\ntrain_test_split(X)\n")
    report = scan_code(tmp_path)
    statuses = {r.name.replace("\\", "/").split("/")[-1].rstrip("]"): r.status for r in report}
    assert statuses == {"broken.py": Status.SKIP, "clean.py": Status.PASS,
                        "leaky.py": Status.FAIL}
    assert not report.passed
    leaky = report.failures[0]
    assert leaky.details[0]["rule"] == "LC001"
    assert leaky.suggestion


def test_scan_code_warn_only_and_strict(tmp_path):
    f = tmp_path / "warn.py"
    f.write_text("df = df.fillna(df.mean())\ntrain_test_split(df)\n")
    assert scan_code(str(f)).passed
    assert not scan_code(str(f), strict=True).passed


def test_scan_code_empty_and_missing(tmp_path):
    report = scan_code(tmp_path)
    assert report.results[0].status == Status.SKIP
    with pytest.raises(FileNotFoundError):
        scan_code(tmp_path / "missing.py")


def test_examples_are_classified_correctly():
    from pathlib import Path

    examples = Path(__file__).resolve().parent.parent / "examples"
    leaky = scan_file(examples / "leaky_pipeline.py")
    assert {f.rule for f in leaky} == {"LC001", "LC003", "LC004"}
    assert scan_file(examples / "clean_pipeline.py") == []
