import pandas as pd
import pytest
from sklearn.model_selection import KFold, TimeSeriesSplit

from ml_leakcheck import Status, check_temporal_cutoff, check_temporal_folds


def test_cutoff_pass(clean_split):
    train, test = clean_split
    result = check_temporal_cutoff(train, test, "ts")
    assert result.status == Status.PASS


def test_cutoff_fail_when_test_precedes_train():
    train = pd.DataFrame({"ts": pd.date_range("2023-01-01", periods=10, freq="D")})
    test = pd.DataFrame({"ts": pd.date_range("2023-01-05", periods=10, freq="D")})
    result = check_temporal_cutoff(train, test, "ts")
    assert result.status == Status.FAIL
    assert result.metrics["test_rows_before_train_end"] == 5
    assert result.offending == ["ts"]


def test_cutoff_boundary_warns():
    train = pd.DataFrame({"ts": ["2023-01-01", "2023-01-10"]})
    test = pd.DataFrame({"ts": ["2023-01-10", "2023-01-20"]})
    assert check_temporal_cutoff(train, test, "ts").status == Status.WARN


def test_cutoff_min_gap_warns_and_passes():
    train = pd.DataFrame({"ts": pd.to_datetime(["2023-01-01", "2023-01-10"])})
    test = pd.DataFrame({"ts": pd.to_datetime(["2023-01-12", "2023-01-20"])})
    assert check_temporal_cutoff(train, test, "ts", min_gap="7D").status == Status.WARN
    assert check_temporal_cutoff(train, test, "ts", min_gap="1D").status == Status.PASS


def test_cutoff_numeric_time_and_timezones():
    train = pd.DataFrame({"lap": [1, 2, 3]})
    test = pd.DataFrame({"lap": [2, 4]})
    assert check_temporal_cutoff(train, test, "lap").status == Status.FAIL
    train = pd.DataFrame({"ts": pd.date_range("2023-01-01", periods=3, tz="Europe/Istanbul")})
    test = pd.DataFrame({"ts": pd.date_range("2023-02-01", periods=3, tz="UTC")})
    assert check_temporal_cutoff(train, test, "ts").status == Status.PASS


def test_cutoff_unparsable_skips():
    train = pd.DataFrame({"ts": ["foo", "bar"]})
    test = pd.DataFrame({"ts": ["baz"]})
    assert check_temporal_cutoff(train, test, "ts").status == Status.SKIP


def test_cutoff_missing_column():
    with pytest.raises(KeyError):
        check_temporal_cutoff(pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [1]}), "ts")


@pytest.fixture
def series_df():
    return pd.DataFrame({"ts": pd.date_range("2023-01-01", periods=100, freq="D"),
                         "x": range(100)})


def test_folds_time_series_split_pass(series_df):
    result = check_temporal_folds(series_df, "ts", TimeSeriesSplit(n_splits=4).split(series_df))
    assert result.status == Status.PASS
    assert result.metrics["n_folds"] == 4
    assert len(result.details) == 4


def test_folds_shuffled_kfold_fail(series_df):
    folds = KFold(5, shuffle=True, random_state=0).split(series_df)
    result = check_temporal_folds(series_df, "ts", folds)
    assert result.status == Status.FAIL
    assert result.metrics["failing_folds"] >= 1


def test_folds_gap_and_non_expanding_warn(series_df):
    folds = TimeSeriesSplit(n_splits=3).split(series_df)
    assert check_temporal_folds(series_df, "ts", folds, min_gap="5D").status == Status.WARN
    sliding = [
        (list(range(0, 20)), list(range(20, 30))),
        (list(range(10, 30)), list(range(30, 40))),
    ]
    result = check_temporal_folds(series_df, "ts", sliding)
    assert result.status == Status.WARN
    assert "not expanding" in result.details[1]["issues"]
    assert check_temporal_folds(series_df, "ts", sliding, require_expanding=False).passed


def test_folds_boundary_and_intersection():
    df = pd.DataFrame({"ts": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-02",
                                             "2023-01-03"])})
    boundary = check_temporal_folds(df, "ts", [([0, 1], [2, 3])])
    assert boundary.status == Status.WARN
    overlap = check_temporal_folds(df, "ts", [([0, 1], [1, 3])])
    assert overlap.status == Status.FAIL


def test_folds_empty_skips(series_df):
    assert check_temporal_folds(series_df, "ts", []).status == Status.SKIP
