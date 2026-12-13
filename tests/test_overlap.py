import numpy as np
import pandas as pd
import pytest

from ml_leakcheck import Status, check_duplicates, check_entity_overlap


def test_no_duplicates_pass(clean_split):
    train, test = clean_split
    result = check_duplicates(train, test, exclude=["y"])
    assert result.status == Status.PASS
    assert result.metrics["duplicate_rows"] == 0


def test_duplicates_fail(leaky_split):
    train, test = leaky_split
    result = check_duplicates(train, test, exclude=["y"])
    assert result.status == Status.FAIL
    assert result.metrics["duplicate_rows"] == 30
    assert result.offending  # sample indices reported
    assert result.suggestion


def test_duplicates_warn_below_ratio():
    train = pd.DataFrame({"a": range(100), "b": range(100)})
    test = pd.DataFrame({"a": [0] + list(range(1000, 1199)), "b": [0] + list(range(1000, 1199))})
    result = check_duplicates(train, test, fail_ratio=0.05)
    assert result.status == Status.WARN
    assert result.metrics["duplicate_rows"] == 1


def test_duplicates_int_float_and_nan_equivalence():
    train = pd.DataFrame({"a": [1, 2, 3], "b": ["x", None, "z"]})
    test = pd.DataFrame({"a": [1.0, 2.0, 9.0], "b": ["x", None, "q"]})
    result = check_duplicates(train, test)
    assert result.metrics["duplicate_rows"] == 2


def test_duplicates_skip_cases():
    train = pd.DataFrame({"a": [1]})
    assert check_duplicates(train, pd.DataFrame({"b": [1]})).status == Status.SKIP
    assert check_duplicates(train, pd.DataFrame({"a": []})).status == Status.SKIP


def test_entity_overlap_pass(clean_split):
    train, test = clean_split
    result = check_entity_overlap(train, test, "customer_id")
    assert result.status == Status.PASS
    assert result.name == "entity_overlap[customer_id]"


def test_entity_overlap_fail(leaky_split):
    train, test = leaky_split
    result = check_entity_overlap(train, test, "customer_id")
    assert result.status == Status.FAIL
    assert result.metrics["shared_entities"] == 30
    assert set(result.offending) <= set(train["customer_id"])


def test_entity_overlap_warn_with_tolerance(leaky_split):
    train, test = leaky_split
    result = check_entity_overlap(train, test, "customer_id", fail_ratio=0.5)
    assert result.status == Status.WARN


def test_entity_overlap_composite_key():
    train = pd.DataFrame({"store": [1, 1, 2], "item": ["a", "b", "a"]})
    test = pd.DataFrame({"store": [1, 2], "item": ["a", "b"]})
    result = check_entity_overlap(train, test, ["store", "item"])
    assert result.metrics["shared_entities"] == 1
    assert result.status == Status.FAIL


def test_entity_overlap_missing_column_raises(clean_split):
    train, test = clean_split
    with pytest.raises(KeyError):
        check_entity_overlap(train, test, "nope")


def test_entity_overlap_empty_test_skips():
    train = pd.DataFrame({"id": [1, 2]})
    test = pd.DataFrame({"id": [np.nan]})
    assert check_entity_overlap(train, test, "id").status == Status.SKIP
