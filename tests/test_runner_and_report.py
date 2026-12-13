import json

import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from ml_leakcheck import AVAILABLE_CHECKS, CheckResult, LeakageReport, Status, check_leakage

KW = dict(target="y", time_col="ts", entity_col="customer_id", adversarial_model="random_forest")


def test_clean_split_passes(clean_split):
    train, test = clean_split
    report = check_leakage(train, test, **KW)
    assert report.passed, report.to_text()
    names = [r.name for r in report]
    assert names == ["duplicate_rows", "entity_overlap[customer_id]", "temporal_cutoff",
                     "target_leakage", "adversarial_validation"]


def test_leaky_split_fails(leaky_split):
    train, test = leaky_split
    report = check_leakage(train, test, **KW)
    assert not report.passed
    failed = {r.name for r in report.failures}
    assert {"duplicate_rows", "entity_overlap[customer_id]", "temporal_cutoff",
            "target_leakage"} <= failed
    assert "leak" in report["target_leakage"].offending


def test_checks_and_skip_selection(clean_split):
    train, test = clean_split
    report = check_leakage(train, test, checks=["duplicates", "temporal"], time_col="ts")
    assert [r.name for r in report] == ["duplicate_rows", "temporal_cutoff"]
    report = check_leakage(train, test, skip=list(AVAILABLE_CHECKS))
    assert len(report) == 0 and report.passed
    with pytest.raises(ValueError):
        check_leakage(train, test, checks=["bogus"])
    with pytest.raises(TypeError):
        check_leakage(train.values, test)


def test_features_argument(clean_split):
    train, test = clean_split
    report = check_leakage(train, test, target="y", features=["x1"],
                           checks=["target", "duplicates"])
    assert report["target_leakage"].metrics["n_features"] == 1


def test_cv_folds_validated(clean_split):
    train, test = clean_split
    folds = list(TimeSeriesSplit(3).split(train))
    report = check_leakage(train, test, time_col="ts", checks=["temporal"], cv_folds=folds)
    assert report["temporal_folds"].status == Status.PASS


def test_crashing_check_reported_as_skip(clean_split, monkeypatch):
    import ml_leakcheck.core.runner as runner

    def boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(runner, "check_duplicates", boom)
    train, test = clean_split
    report = check_leakage(train, test, checks=["duplicates"])
    assert report.results[0].status == Status.SKIP
    assert "kaboom" in report.results[0].message
    assert "traceback" in report.to_markdown() or "```" in report.to_markdown()
    with pytest.raises(RuntimeError):
        check_leakage(train, test, checks=["duplicates"], raise_errors=True)


def test_strict_mode_treats_warnings_as_failures():
    train = pd.DataFrame({"ts": ["2023-01-01", "2023-01-10"], "x": [1, 2]})
    test = pd.DataFrame({"ts": ["2023-01-10", "2023-01-20"], "x": [3, 4]})
    lenient = check_leakage(train, test, time_col="ts", checks=["temporal"])
    strict = check_leakage(train, test, time_col="ts", checks=["temporal"], strict=True)
    assert lenient.passed and not strict.passed


# ------------------------------------------------------------------ report object
def _sample_report() -> LeakageReport:
    return LeakageReport(results=[
        CheckResult("a", Status.PASS, "ok", metrics={"auc": 0.51}),
        CheckResult("b", Status.WARN, "hmm | pipe", metrics={"ratio": 0.2},
                    offending=[f"c{i}" for i in range(15)], suggestion="fix it",
                    details=[{"feature": "f", "status": "WARN", "score": 0.91}]),
        CheckResult("c", Status.FAIL, "bad", metrics={"n": 3}, offending=["x"],
                    suggestion="really fix it",
                    details=[{"location": "f.py:1", "rule": "LC001", "code": "x = 1"}]),
        CheckResult("d", Status.SKIP, "skipped"),
    ])


def test_report_verdict_and_accessors():
    report = _sample_report()
    assert not report.passed
    assert report.status == Status.FAIL
    assert [r.name for r in report.failures] == ["c"]
    assert [r.name for r in report.warnings] == ["b"]
    assert report["a"].headline_metric == "auc=0.51"
    assert CheckResult("z", Status.PASS, "").headline_metric == "-"
    assert "1 failed, 1 warnings, 1 passed, 1 skipped" in report.summary()
    assert bool(LeakageReport()) and LeakageReport().passed
    with pytest.raises(KeyError):
        report["missing"]
    assert Status.worst([]) == Status.PASS
    assert Status.FAIL.emoji == "❌"


def test_report_serialisation():
    import numpy as np

    report = _sample_report()
    report.results[0].metrics["np"] = np.float64(0.5)
    report.results[0].metrics["ts"] = pd.Timestamp("2023-01-01")
    data = json.loads(report.to_json())
    assert data["passed"] is False
    assert data["results"][2]["status"] == "FAIL"
    assert data["results"][0]["metrics"]["ts"].startswith("2023-01-01")

    md = report.to_markdown()
    assert md.startswith("<!-- ml-leakcheck-report -->")
    assert "Leakage detected" in md
    assert "hmm \\| pipe" in md
    assert "(+5 more)" in md
    assert "<details open>" in md

    text = str(report)
    assert "[FAIL] c" in text and "fix: really fix it" in text and "f.py:1 LC001" in text

    merged = LeakageReport.merge([report, LeakageReport([CheckResult("e", Status.PASS, "")])])
    assert len(merged) == 5


def test_markdown_variants():
    from ml_leakcheck.formatters.markdown import render_markdown

    assert "No checks were run" in render_markdown(LeakageReport())
    warn_only = LeakageReport([CheckResult("w", Status.WARN, "w")])
    assert "Passed with warnings" in warn_only.to_markdown()
    ok = LeakageReport([CheckResult("p", Status.PASS, "fine", details=[{"k": 1}])], strict=True)
    md = render_markdown(ok, include_passed_details=True)
    assert "No leakage detected" in md and "strict mode" in md and "| k |" in md
    assert "No checks were run." in LeakageReport().to_text()


def test_print_report_plain(capsys):
    from ml_leakcheck.formatters.terminal import print_report

    print_report(_sample_report(), force_plain=True)
    assert "LEAKAGE DETECTED" in capsys.readouterr().out
