import pytest

from ml_leakcheck import assert_no_code_leakage, assert_no_leakage
from ml_leakcheck.pytest_plugin import LeakageError, LeakCheck

pytest_plugins = ["pytester"]
KW = dict(target="y", time_col="ts", entity_col="customer_id", adversarial_model="random_forest")


def test_assert_no_leakage_passes_and_returns_report(clean_split):
    train, test = clean_split
    report = assert_no_leakage(train, test, **KW)
    assert report.passed


def test_assert_no_leakage_raises_with_markdown(leaky_split):
    train, test = leaky_split
    with pytest.raises(LeakageError) as exc:
        assert_no_leakage(train, test, **KW)
    assert "LEAKAGE DETECTED" in str(exc.value)
    assert exc.value.report.failures
    assert isinstance(exc.value, AssertionError)


def test_assert_no_code_leakage(tmp_path):
    good = tmp_path / "good.py"
    good.write_text("x = 1\n")
    assert assert_no_code_leakage(good).passed
    bad = tmp_path / "bad.py"
    bad.write_text("X = PCA().fit_transform(X)\ntrain_test_split(X)\n")
    with pytest.raises(LeakageError):
        assert_no_code_leakage(bad)


def test_fixture_records_reports(leakcheck, clean_split, leaky_split, tmp_path):
    train, test = clean_split
    report = leakcheck.assert_clean(train, test, **KW)
    assert report.passed
    assert leakcheck.reports[-1] is report
    assert leakcheck.test_id in report.title
    with pytest.raises(LeakageError):
        leakcheck.assert_clean(*leaky_split, **KW)
    good = tmp_path / "ok.py"
    good.write_text("y = 2\n")
    assert leakcheck.assert_clean_code(good).passed
    bad = tmp_path / "bad.py"
    bad.write_text("X = PCA().fit_transform(X)\ntrain_test_split(X)\n")
    with pytest.raises(LeakageError):
        leakcheck.assert_clean_code(bad)


def test_leakcheck_helper_standalone(clean_split):
    helper = LeakCheck(strict=True)
    report = helper.check(*clean_split, checks=["duplicates"])
    assert report.strict and helper.reports == [report]


def test_plugin_options_and_markdown_report(pytester):
    pytester.makeconftest("""
        import pandas as pd
        import pytest

        @pytest.fixture
        def frames():
            train = pd.DataFrame(
                {"id": [1, 2, 3], "ts": ["2023-01-01", "2023-01-02", "2023-01-03"]}
            )
            test = pd.DataFrame({"id": [3, 4], "ts": ["2023-01-03", "2023-01-05"]})
            return train, test
    """)
    pytester.makepyfile("""
        def test_overlap(leakcheck, frames):
            report = leakcheck.check(*frames, entity_col="id", checks=["entity_overlap"])
            assert not report.passed

        def test_boundary(leakcheck, frames):
            report = leakcheck.check(*frames, time_col="ts", checks=["temporal"])
            assert report.passed == (not leakcheck.strict)
    """)
    result = pytester.runpytest("--leakcheck-report=out/report.md", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*ml-leakcheck*", "*LEAKAGE DETECTED*"])
    content = (pytester.path / "out" / "report.md").read_text(encoding="utf-8")
    assert content.count("<!-- ml-leakcheck-report -->") == 2

    strict = pytester.runpytest("--leakcheck-strict")
    strict.assert_outcomes(passed=2)


def test_plugin_report_without_checks(pytester):
    pytester.makepyfile("def test_nothing():\n    assert True\n")
    result = pytester.runpytest("--leakcheck-report=empty.md")
    result.assert_outcomes(passed=1)
    assert "No leakage checks recorded" in (pytester.path / "empty.md").read_text(encoding="utf-8")
