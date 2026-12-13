# ml-leakcheck

[![PyPI version](https://img.shields.io/pypi/v/ml-leakcheck.svg)](https://pypi.org/project/ml-leakcheck/)
[![CI](https://github.com/mervebyrk/ml-leakcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/mervebyrk/ml-leakcheck/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)

**Catch data leakage in tabular and time-series ML projects before it reaches production.**

`ml-leakcheck` is a lightweight Python library, CLI tool, and `pytest` plugin that detects data leakage at both the **dataset level** (runtime) and the **code level** (static AST analysis), and formats red/green Markdown reports for GitHub Pull Requests.

- **Lightweight core:** depends only on `numpy`, `pandas`, and `scikit-learn` (`rich`, `lightgbm`, and `pyarrow` are optional extras).
- **CI-first:** ships with a `pytest` plugin, exit codes, and a ready-to-copy GitHub Actions PR leakage gate.
- **Fast & deterministic:** fixed `random_state` and automatic subsampling (default 20,000 rows) keep CI checks to a few seconds.

---

## Installation

```bash
pip install ml-leakcheck
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/mervebyrk/ml-leakcheck.git
```

Optional extras:

```bash
pip install "ml-leakcheck[rich]"      # colourised terminal tables
pip install "ml-leakcheck[lightgbm]"  # LightGBM backend for adversarial validation
pip install "ml-leakcheck[parquet]"   # Parquet / Feather CLI support
pip install "ml-leakcheck[all]"       # all optional extras
```

For local development:

```bash
pip install -e ".[dev,all]"
```

---

## What It Checks

### 1. Runtime Dataset Checks (`check_leakage`)

| Check | What it detects | Default rule |
| :--- | :--- | :--- |
| **`duplicate_rows`** | Exact duplicate rows shared between train and test | `FAIL` if ratio ≥ `0.01`, `WARN` if any duplicate |
| **`entity_overlap`** | Shared entity/group IDs (`customer_id`, composite keys) across splits | `FAIL` on any overlap (`fail_ratio=0.0`) |
| **`temporal_cutoff`** & **`temporal_folds`** | Test timestamps earlier than train max, missing embargo `min_gap`, or invalid expanding-window CV folds | `FAIL` on past leakage, `WARN` on boundary / small gap |
| **`target_leakage`** | Single features with suspiciously high univariate out-of-fold AUC (classification) or correlation / tree $R^2$ (regression) | `FAIL` ≥ `0.95`, `WARN` ≥ `0.90` |
| **`adversarial_validation`** | Lightweight classifier (LightGBM or RandomForest, grouped by `entity_col` when provided) separating train from test | `FAIL` if AUC > `0.60`, lists top N culprit features |

### 2. Static Code (AST) Scanner (`scan_code`)

Supports both `.py` files and Jupyter `.ipynb` notebooks:

| Rule | Severity | Description |
| :--- | :---: | :--- |
| **`LC001`** | `FAIL` | Transformer (`StandardScaler`, `SimpleImputer`, `TargetEncoder`, `SelectKBest`, `PCA`, `ColumnTransformer`, ...) fitted on the full dataset before `train_test_split` / CV |
| **`LC002`** | `FAIL` | Resampler (`SMOTE`, `ADASYN`, `RandomOverSampler`, ...) applied before the split |
| **`LC003`** | `WARN` | Missing values filled with a global statistic (`df.fillna(df.mean())`) before the split |
| **`LC004`** | `FAIL` | Transformer or model fitted directly on test data (`scaler.fit(X_test)`) |

Suppress a specific line with `# leakcheck: ignore` or `# noqa: LC001`.

---

## Quick Start

### Python / `pytest`

```python
from ml_leakcheck import check_leakage

def test_no_data_leakage(train_df, test_df):
    report = check_leakage(
        train=train_df,
        test=test_df,
        target="is_fraud",
        time_col="event_timestamp",
        entity_col="customer_id",
        adversarial_auc_threshold=0.60,
    )
    assert report.passed, report.to_markdown()
```

Or use the built-in assertion helpers and `leakcheck` pytest fixture:

```python
from ml_leakcheck import assert_no_code_leakage, assert_no_leakage

def test_pipeline_clean(leakcheck, train_df, test_df):
    leakcheck.assert_clean(train_df, test_df, target="default", time_col="application_date")
    leakcheck.assert_clean_code("src/pipeline.py")
```

Run pytest and export a combined Markdown report for CI:

```bash
pytest --leakcheck-report=reports/leakage.md
pytest --leakcheck-strict   # fail on WARN as well as FAIL
```

### CLI

```bash
# Dataset checks (CSV, TSV, Parquet, Feather, JSON/JSONL, Pickle, Excel)
ml-leakcheck check-data \
  --train data/train.parquet \
  --test data/test.parquet \
  --target label \
  --time-col created_at \
  --entity-col customer_id \
  --format markdown > leakage_report.md

# Static code scan (.py and .ipynb)
ml-leakcheck scan-code src/ notebooks/

# List all static analysis rules
ml-leakcheck rules
```

Exit codes: `0` = passed, `1` = leakage detected, `2` = input/usage error.

---

## GitHub Actions PR Leakage Gate

Copy [`.github/workflows/example-leak-gate.yml`](.github/workflows/example-leak-gate.yml) into your repository to automatically run `ml-leakcheck scan-code` and `ml-leakcheck check-data` on every Pull Request and post (or update in place) a red/green Markdown summary table as a PR comment and job summary.

<details>
<summary>Example PR report output</summary>

> **4** failed · **0** warnings · **1** passed · **0** skipped
>
> | | Check | Status | Key metric | Summary |
> |:-:|---|:-:|---|---|
> | ❌ | `duplicate_rows` | **FAIL** | duplicate_ratio=0.1066 | 128 test rows (10.66%) are exact copies of train rows. |
> | ❌ | `entity_overlap[customer_id]` | **FAIL** | overlap_ratio=0.8754 | 731 of 835 test entities (87.54%) in 'customer_id' also appear in train. |
> | ❌ | `temporal_cutoff` | **FAIL** | test_rows_before_train_end=1200 | 1200 test rows (99.92%) are earlier than the latest train timestamp. |
> | ❌ | `target_leakage` | **FAIL** | max_auc=0.9794 | 1 feature(s) predict 'default' almost perfectly on their own: `sent_to_collections` |
> | ✅ | `adversarial_validation` | **PASS** | auc=0.502 | Train and test are indistinguishable (AUC=0.502 ≤ 0.6). |

</details>

---

## Try the End-to-End Demo

- **Interactive notebook (with rendered outputs):** [`examples/demo.ipynb`](examples/demo.ipynb) — compares a leaky credit-risk split (inflated **0.986 AUC**) against a clean split (**0.664 AUC**), validates time-series CV folds, and scans `leaky_pipeline.py` vs. `clean_pipeline.py`.
- **CLI / script demo:**

```bash
python examples/leaky_vs_clean_demo.py
python examples/leaky_vs_clean_demo.py --format markdown
```

- **Live GitHub Actions demo:** Open **Actions → Leakage gate → Run workflow** and pick either `clean` (green report) or `leaky` (red report) to inspect the rendered Markdown summary directly in GitHub.

---

## License

MIT — see [LICENSE](LICENSE).
