"""A deliberately LEAKY training script — `ml-leakcheck scan-code` should flag it.

    ml-leakcheck scan-code examples/leaky_pipeline.py
"""

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("examples/data/leaky_train.csv")
X = df[["age", "income", "loan_amount", "credit_score", "num_late_payments"]]
y = df["default"]

# LC003: imputation statistic computed on the whole dataset
X = X.fillna(X.mean())

# LC001: scaler fitted on all rows, test rows included
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# LC001: supervised feature selection sees the test labels
X_selected = SelectKBest(f_classif, k=4).fit_transform(X_scaled, y)

X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=0)

# LC004: fitting a transformer on the test split
pca = PCA(n_components=3)
X_test_pca = pca.fit_transform(X_test)

model = LogisticRegression().fit(X_train, y_train)
print("test accuracy:", model.score(X_test, y_test))
print("cv:", cross_val_score(LogisticRegression(), X_selected, y, cv=5).mean())
