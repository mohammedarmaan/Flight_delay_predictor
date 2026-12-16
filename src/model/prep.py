"""Model inputs (Step 4; D-024 item 1).

Every model sees the same 56 ``feature`` columns of ``FEATURES`` as one float32 matrix:

* the four string columns (``carrier``, ``origin``, ``dest``, ``prev_leg_status``) as
  integer codes into their sorted training categories. A category not seen in training
  becomes NaN, so it never fails and never borrows another category's code;
* booleans as 0/1, integers and floats as they are, and missing values as NaN.

The trees and LightGBM use this matrix directly (NaN natively; LightGBM treats the four
code columns as categorical). Logistic regression adds one-hot encoding, median
imputation with missing-value flags and scaling, all fitted on training rows only
(``logreg_pipeline``).
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import schemas as S

FEATURE_COLUMNS: List[str] = S.FEATURES.feature_columns
STRING_COLUMNS = ["carrier", "origin", "dest", "prev_leg_status"]
ONEHOT_COLUMNS = STRING_COLUMNS + ["dep_hour_local", "month", "day_of_week"]
NUMERIC_COLUMNS = [c for c in FEATURE_COLUMNS if c not in ONEHOT_COLUMNS]
STRING_IDX = [FEATURE_COLUMNS.index(c) for c in STRING_COLUMNS]
ONEHOT_IDX = [FEATURE_COLUMNS.index(c) for c in ONEHOT_COLUMNS]
NUMERIC_IDX = [FEATURE_COLUMNS.index(c) for c in NUMERIC_COLUMNS]
ONEHOT_MIN_FREQUENCY = 100

Categories = Dict[str, List[str]]


def fit_categories(train: pd.DataFrame) -> Categories:
    """Sorted categories of each string column, from training rows only."""
    return {c: sorted(train[c].dropna().astype(str).unique()) for c in STRING_COLUMNS}


def to_matrix(df: pd.DataFrame, categories: Categories) -> np.ndarray:
    """The 56 feature columns as a float32 matrix (rows in ``df`` order)."""
    X = np.empty((len(df), len(FEATURE_COLUMNS)), dtype="float32")
    for j, c in enumerate(FEATURE_COLUMNS):
        s = df[c]
        if c in categories:
            codes = pd.Categorical(s.astype("object"), categories=categories[c]).codes
            col = codes.astype("float32")
            col[codes < 0] = np.nan                      # unseen or missing
            X[:, j] = col
        else:
            X[:, j] = s.astype("float32").to_numpy(dtype="float32", na_value=np.nan)
    return X


def logreg_pipeline(C: float, max_iter: int = 1000):
    """One-hot + median imputation with flags + scaling, then balanced logistic regression.

    Columns are given by position in the ``to_matrix`` output. One-hot categories with
    fewer than ``ONEHOT_MIN_FREQUENCY`` training rows are pooled; unseen ones (NaN
    codes) are encoded as all zeros.
    """
    pre = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=ONEHOT_MIN_FREQUENCY), ONEHOT_IDX),
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         NUMERIC_IDX),
    ])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter, solver="lbfgs")
    return make_pipeline(pre, clf)
