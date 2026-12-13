"""End-to-end demo: a leaky vs. a clean train/test split on a synthetic credit-risk dataset.

Run::

    python examples/leaky_vs_clean_demo.py                 # print both reports
    python examples/leaky_vs_clean_demo.py --format markdown
    python examples/leaky_vs_clean_demo.py --export examples/data   # write CSVs for the CLI

The *leaky* scenario contains every classic mistake:

* a post-event feature (``sent_to_collections``) that is only known after a default,
* duplicated application rows,
* the same customers in train and test,
* a random (shuffled) split of time-ordered data.

The *clean* scenario deduplicates, drops the post-event feature, splits chronologically and
evaluates only on customers never seen during training.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ml_leakcheck import LeakageReport, check_leakage, scan_code

HERE = Path(__file__).resolve().parent


def make_credit_data(n_customers: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customers = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n_customers)],
        "age": rng.integers(21, 70, n_customers),
        "income": rng.lognormal(10.5, 0.4, n_customers).round(0),
        "region": rng.choice(["north", "south", "east", "west"], n_customers),
        "employment_type": rng.choice(["salaried", "self_employed", "contract"], n_customers,
                                      p=[0.6, 0.25, 0.15]),
    })
    apps_per_customer = rng.integers(1, 6, n_customers)
    apps = customers.loc[customers.index.repeat(apps_per_customer)].reset_index(drop=True)
    n = len(apps)
    start = pd.Timestamp("2022-01-01")
    apps["application_date"] = start + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    apps["loan_amount"] = (apps["income"] * rng.uniform(0.1, 0.8, n)).round(0)
    apps["credit_score"] = np.clip(rng.normal(650, 70, n), 300, 850).round(0)
    apps["num_late_payments"] = rng.poisson(1.0, n)
    logit = (
        -2.0
        + 0.9 * (apps["loan_amount"] / apps["income"])
        - 0.012 * (apps["credit_score"] - 650)
        + 0.35 * apps["num_late_payments"]
        + 0.4 * (apps["employment_type"] == "contract")
    )
    apps["default"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    # Post-event information: only known *after* the customer defaulted.
    apps["sent_to_collections"] = np.where(
        apps["default"] == 1, rng.uniform(size=n) < 0.97, rng.uniform(size=n) < 0.01
    ).astype(int)
    return apps.sort_values("application_date").reset_index(drop=True)


def leaky_split(df: pd.DataFrame, seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Mistakes: duplicated rows, random split of temporal data, shared customers,
    # post-event feature kept.
    dupes = df.sample(frac=0.05, random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True)
    return train_test_split(df, test_size=0.25, random_state=seed)


def clean_split(df: pd.DataFrame, cutoff: str = "2023-07-01") -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.drop(columns=["sent_to_collections"]).drop_duplicates()
    train = df[df["application_date"] < cutoff]
    test = df[df["application_date"] >= cutoff]
    test = test[~test["customer_id"].isin(train["customer_id"])]  # unseen customers only
    return train, test


def run_checks(train: pd.DataFrame, test: pd.DataFrame, title: str) -> LeakageReport:
    report = check_leakage(
        train, test,
        target="default",
        time_col="application_date",
        entity_col="customer_id",
        adversarial_auc_threshold=0.60,
    )
    report.title = title
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=["text", "markdown"], default="text")
    parser.add_argument("--export", metavar="DIR",
                        help="Write clean (train/test.csv) and leaky (leaky_*.csv) splits.")
    args = parser.parse_args()

    data = make_credit_data()
    leaky_train, leaky_test = leaky_split(data)
    clean_train, clean_test = clean_split(data)

    if args.export:
        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=True)
        clean_train.to_csv(out / "train.csv", index=False)
        clean_test.to_csv(out / "test.csv", index=False)
        leaky_train.to_csv(out / "leaky_train.csv", index=False)
        leaky_test.to_csv(out / "leaky_test.csv", index=False)
        print(f"Wrote clean and leaky splits to {out}/")
        return

    reports = [
        run_checks(leaky_train, leaky_test, "🚨 Leaky split"),
        run_checks(clean_train, clean_test, "🧼 Clean split"),
        scan_code([HERE / "leaky_pipeline.py", HERE / "clean_pipeline.py"]),
    ]
    for report in reports:
        print(report.to_markdown() if args.format == "markdown" else report.to_text())
        print()


if __name__ == "__main__":
    main()
