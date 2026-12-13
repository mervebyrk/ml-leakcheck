import json

import pandas as pd
import pytest

from ml_leakcheck.cli import load_table, main


@pytest.fixture
def csv_split(tmp_path, clean_split, leaky_split):
    paths = {}
    for name, (train, test) in {"clean": clean_split, "leaky": leaky_split}.items():
        tr, te = tmp_path / f"{name}_train.csv", tmp_path / f"{name}_test.csv"
        train.to_csv(tr, index=False)
        test.to_csv(te, index=False)
        paths[name] = (str(tr), str(te))
    return paths


ARGS = ["--target", "y", "--time-col", "ts", "--entity-col", "customer_id",
        "--model", "random_forest"]


def test_check_data_clean_exit_zero(csv_split, capsys):
    train, test = csv_split["clean"]
    code = main(["check-data", "--train", train, "--test", test, *ARGS, "--format", "plain"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "PASSED" in out


def test_check_data_leaky_markdown_to_file(csv_split, tmp_path, capsys):
    train, test = csv_split["leaky"]
    out_file = tmp_path / "reports" / "leak.md"
    code = main(["check-data", "--train", train, "--test", test, *ARGS,
                 "--format", "markdown", "--output", str(out_file)])
    assert code == 1
    assert "LEAKAGE DETECTED" in capsys.readouterr().err
    assert "❌" in out_file.read_text(encoding="utf-8")


def test_check_data_json_and_fail_on_never(csv_split, capsys):
    train, test = csv_split["leaky"]
    code = main(["check-data", "--train", train, "--test", test, "--checks", "duplicates",
                 "--format", "json", "--fail-on", "never"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["results"][0]["name"] == "duplicate_rows"


def test_fail_on_warn(tmp_path, capsys):
    pd.DataFrame({"ts": ["2023-01-01", "2023-01-10"]}).to_csv(tmp_path / "a.csv", index=False)
    pd.DataFrame({"ts": ["2023-01-10", "2023-01-11"]}).to_csv(tmp_path / "b.csv", index=False)
    base = ["check-data", "--train", str(tmp_path / "a.csv"), "--test", str(tmp_path / "b.csv"),
            "--time-col", "ts", "--checks", "temporal", "--format", "plain"]
    assert main(base) == 0
    assert main(base + ["--fail-on", "warn"]) == 1
    text_out = tmp_path / "out.txt"
    assert main(base + ["--output", str(text_out)]) == 0
    assert "temporal_cutoff" in text_out.read_text(encoding="utf-8")


def test_scan_code_command(tmp_path, capsys):
    leaky = tmp_path / "p.py"
    leaky.write_text("X = StandardScaler().fit_transform(X)\ntrain_test_split(X)\n")
    assert main(["scan-code", str(leaky), "--format", "plain"]) == 1
    assert "LC001" in capsys.readouterr().out
    clean = tmp_path / "c.py"
    clean.write_text("print('hi')\n")
    assert main(["scan-code", str(clean), "--format", "markdown"]) == 0


def test_rules_and_errors(capsys, tmp_path):
    assert main(["rules"]) == 0
    assert "LC004" in capsys.readouterr().out
    assert main(["scan-code", str(tmp_path / "nope.py")]) == 2
    assert main(["check-data", "--train", "missing.csv", "--test", "missing.csv"]) == 2
    bad = tmp_path / "x.unknown"
    bad.write_text("")
    assert main(["check-data", "--train", str(bad), "--test", str(bad)]) == 2
    assert "error" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--version"])


def test_load_table_formats(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    df.to_csv(tmp_path / "d.csv.gz", index=False)
    df.to_csv(tmp_path / "d.tsv", sep="\t", index=False)
    df.to_json(tmp_path / "d.jsonl", orient="records", lines=True)
    df.to_pickle(tmp_path / "d.pkl")
    for name in ["d.csv.gz", "d.tsv", "d.jsonl", "d.pkl"]:
        loaded = load_table(str(tmp_path / name))
        assert list(loaded.columns) == ["a", "b"] and len(loaded) == 2
