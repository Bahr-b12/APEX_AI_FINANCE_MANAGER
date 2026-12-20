"""Leak-free feature engineering built entirely from scikit-learn components.

The full model is one ``sklearn.pipeline.Pipeline``::

    CreditFeatureEngineer   stateless, row-wise domain features (utilisation, repayment
                            ratios, delinquency counts, signed-log amounts, decoded categories)
    ColumnTransformer       continuous: IQR clip -> median impute (+ missing flags) -> scale
                            ordinal:    median impute -> scale  (repayment status, counts)
                            nominal:    most-frequent impute -> one-hot (sex, education, marriage)
    VarianceThreshold       drop constant columns
    SelectKBest(f_classif)  univariate feature selection; k is a tuned hyper-parameter
    estimator               LogisticRegression / RandomForest / XGBoost / LightGBM

Every stateful step (IQR fences, medians, scaler, encoder, selector) is fitted inside
``Pipeline.fit``; cross-validation refits them on each training fold, so nothing learned
from a validation fold or the test set reaches the model.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MONTHS = range(1, 7)
INPUT_COLUMNS = (
    ["credit_limit", "sex", "education", "marriage", "age"]
    + [f"pay_status_{m}" for m in MONTHS] + [f"bill_amt_{m}" for m in MONTHS] + [f"pay_amt_{m}" for m in MONTHS]
)

SEX = {1: "male", 2: "female"}
# UCI documents 1-4 only; 0, 5 and 6 appear in the data without a definition -> treated as missing.
EDUCATION = {1: "graduate school", 2: "university", 3: "high school", 4: "other"}
MARRIAGE = {1: "married", 2: "single", 3: "other"}  # 0 is undocumented -> missing

CONTINUOUS_FEATURES = (
    ["log_credit_limit", "age"]
    + [f"log_bill_{m}" for m in MONTHS] + [f"log_pay_{m}" for m in MONTHS]
    + ["util_latest", "util_mean", "util_max", "util_trend", "bill_growth",
       "pay_ratio_latest", "pay_ratio_mean", "paid_to_billed"]
)
ORDINAL_FEATURES = (
    [f"pay_status_{m}" for m in MONTHS]
    + ["months_delayed", "max_delay", "delay_trend", "months_paid_full", "months_no_use"]
)
NOMINAL_FEATURES = ["sex", "education", "marriage"]
ENGINEERED_COLUMNS = CONTINUOUS_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES

FEATURE_GLOSSARY = {
    "pay_status_1": "repayment status, Sep 2005 (-2 no use, -1 paid in full, 0 revolving, k = k months late)",
    "util_latest": "September bill / credit limit",
    "util_mean": "average 6-month bill / credit limit",
    "util_max": "highest monthly bill / credit limit",
    "util_trend": "utilisation change, April -> September",
    "bill_growth": "(Sep bill - Apr bill) / credit limit",
    "pay_ratio_latest": "September payment / August bill",
    "pay_ratio_mean": "average payment / previous bill",
    "paid_to_billed": "total paid / total positive billed",
    "months_delayed": "months with a late payment (status > 0)",
    "max_delay": "worst delay in months",
    "delay_trend": "Sep status - Apr status",
    "months_paid_full": "months paid in full (status -1)",
    "months_no_use": "months without card use (status -2)",
    "log_credit_limit": "log(1 + credit limit, NT$)",
}


def signed_log(values: pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log1p(np.abs(values))


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain features from one client's six monthly statements. Stateless: fit learns nothing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> pd.DataFrame:
        frame = pd.DataFrame(X).reindex(columns=INPUT_COLUMNS).apply(pd.to_numeric, errors="coerce")
        out = pd.DataFrame(index=frame.index)
        limit = frame["credit_limit"].where(frame["credit_limit"] > 0)
        bills = frame[[f"bill_amt_{m}" for m in MONTHS]].to_numpy(float)
        pays = frame[[f"pay_amt_{m}" for m in MONTHS]].to_numpy(float)
        status = frame[[f"pay_status_{m}" for m in MONTHS]].to_numpy(float)

        out["log_credit_limit"] = np.log1p(limit)
        out["age"] = frame["age"]
        for m in MONTHS:
            out[f"log_bill_{m}"] = signed_log(frame[f"bill_amt_{m}"])
            out[f"log_pay_{m}"] = signed_log(frame[f"pay_amt_{m}"])

        util = bills / limit.to_numpy()[:, None]
        out["util_latest"] = util[:, 0]
        out["util_mean"] = np.nanmean(util, axis=1) if util.size else np.nan
        out["util_max"] = np.nanmax(util, axis=1) if util.size else np.nan
        out["util_trend"] = util[:, 0] - util[:, 5]
        out["bill_growth"] = (bills[:, 0] - bills[:, 5]) / limit.to_numpy()

        # The payment recorded in month m settles the bill of the previous month (m + 1).
        previous_bill = np.where(bills[:, 1:] > 0, bills[:, 1:], np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.clip(pays[:, :-1] / previous_bill, 0, 1.5)
            out["pay_ratio_latest"] = ratio[:, 0]
            has_bill = ~np.all(np.isnan(ratio), axis=1)
            mean_ratio = np.full(len(out), np.nan)
            mean_ratio[has_bill] = np.nanmean(ratio[has_bill], axis=1)
            out["pay_ratio_mean"] = mean_ratio
            billed = np.clip(bills, 0, None).sum(axis=1)
            out["paid_to_billed"] = np.where(billed > 0, np.clip(pays.sum(axis=1) / billed, 0, 3), np.nan)

        for m in MONTHS:
            out[f"pay_status_{m}"] = frame[f"pay_status_{m}"]
        out["months_delayed"] = (status > 0).sum(axis=1).astype(float)
        out["max_delay"] = np.clip(np.nanmax(status, axis=1), 0, None)
        out["delay_trend"] = status[:, 0] - status[:, 5]
        out["months_paid_full"] = (status == -1).sum(axis=1).astype(float)
        out["months_no_use"] = (status == -2).sum(axis=1).astype(float)

        out["sex"] = frame["sex"].map(SEX).astype(object)
        out["education"] = frame["education"].map(EDUCATION).astype(object)
        out["marriage"] = frame["marriage"].map(MARRIAGE).astype(object)
        out = out.replace([np.inf, -np.inf], np.nan)
        for column in NOMINAL_FEATURES:
            out[column] = out[column].where(out[column].notna(), np.nan)
        return out[ENGINEERED_COLUMNS]

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_COLUMNS, dtype=object)


class IQRClipper(BaseEstimator, TransformerMixin):
    """Cap outliers at Q1 - k*IQR and Q3 + k*IQR; fences are learned on training rows only."""

    def __init__(self, factor: float = 3.0):
        self.factor = factor

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(values, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        self.n_features_in_ = values.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        values = np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)  # NaN passes through
        if hasattr(X, "columns"):
            return pd.DataFrame(values, columns=X.columns, index=X.index)
        return values

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return getattr(self, "feature_names_in_", np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object))


_JSON_SPECIALS = re.compile(r'[\[\]{}",:]')


def safe_category_name(feature: str, category) -> str:
    """One-hot column name without the characters LightGBM rejects."""
    return f"{feature}_{_JSON_SPECIALS.sub('', str(category))}"


def build_column_transformer() -> ColumnTransformer:
    continuous = Pipeline([
        ("clip", IQRClipper(factor=3.0)),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    ordinal = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                  feature_name_combiner=safe_category_name)),
    ])
    return ColumnTransformer([
        ("num", continuous, CONTINUOUS_FEATURES),
        ("ord", ordinal, ORDINAL_FEATURES),
        ("cat", nominal, NOMINAL_FEATURES),
    ])


def build_preprocessor() -> Pipeline:
    """Feature engineering + encoding, without selection or the estimator."""
    return Pipeline([
        ("engineer", CreditFeatureEngineer()),
        ("columns", build_column_transformer()),
    ]).set_output(transform="pandas")


def build_model_pipeline(estimator, k_best="all") -> Pipeline:
    """The full leak-free pipeline that RandomizedSearchCV tunes and the API serves."""
    return Pipeline([
        ("engineer", CreditFeatureEngineer()),
        ("columns", build_column_transformer()),
        ("variance", VarianceThreshold(threshold=0.0)),
        ("select", SelectKBest(score_func=f_classif, k=k_best)),
        ("model", estimator),
    ]).set_output(transform="pandas")


def pretty_feature(name: str) -> str:
    """'num__util_latest' -> 'util_latest'; 'cat__education_university' -> 'education = university'."""
    name = str(name)
    for prefix in ("num__", "ord__"):
        if name.startswith(prefix):
            return name[len(prefix):].replace("missingindicator_", "missing: ")
    if name.startswith("cat__"):
        name = name[len("cat__"):]
        for column in NOMINAL_FEATURES:
            if name.startswith(column + "_"):
                return f"{column} = {name[len(column) + 1:]}"
    return name
