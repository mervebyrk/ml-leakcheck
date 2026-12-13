"""The CLEAN version of `leaky_pipeline.py` — `ml-leakcheck scan-code` reports no findings.

    ml-leakcheck scan-code examples/clean_pipeline.py
"""

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("examples/data/train.csv")
X = df[["age", "income", "loan_amount", "credit_score", "num_late_payments"]]
y = df["default"]

# 1) split first
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# 2) every learned preprocessing step lives inside the pipeline -> fitted on train folds only
pipeline = make_pipeline(
    SimpleImputer(strategy="mean"),
    StandardScaler(),
    SelectKBest(f_classif, k=4),
    LogisticRegression(),
)
print("cv:", cross_val_score(pipeline, X_train, y_train, cv=5).mean())

pipeline.fit(X_train, y_train)
print("test accuracy:", pipeline.score(X_test, y_test))
